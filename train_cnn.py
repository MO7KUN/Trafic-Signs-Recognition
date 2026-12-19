"""CNN sur GTSRB : même protocole que tune_svm.py (validation découpée par track,
Test utilisé une seule fois à la fin).

    python train_cnn.py                 # entraînement complet
    python train_cnn.py --epochs 5      # essai rapide
"""
import argparse
import os
import time

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import GroupShuffleSplit

from cnn_model import SignNet, preparer_image

DATA = "gtsrb"
CACHE = "images_32.npz"


# ------------------------------------------------------------
# 1. Images 32x32 RGB (recadrées sur le ROI), mises en cache
# ------------------------------------------------------------
def charger(csv_name):
    df = pd.read_csv(os.path.join(DATA, csv_name))
    X = []
    for path, x1, y1, x2, y2 in zip(df["Path"], df["Roi.X1"], df["Roi.Y1"],
                                    df["Roi.X2"], df["Roi.Y2"]):
        img = cv2.imread(os.path.join(DATA, path))
        X.append(preparer_image(img[y1:y2 + 1, x1:x2 + 1]))
    return np.array(X, dtype=np.float32), df["ClassId"].values, df["Path"]


def donnees():
    if os.path.exists(CACHE):
        d = np.load(CACHE, allow_pickle=True)
        return d["X_train"], d["y_train"], d["tracks"], d["X_test"], d["y_test"]
    print("Lecture des images (une seule fois, ~3 min)...")
    X_tr, y_tr, paths = charger("Train.csv")
    X_te, y_te, _ = charger("Test.csv")
    tracks = paths.str.split("/").str[-1].str[:11].values   # ex. "00020_00000"
    np.savez(CACHE, X_train=X_tr, y_train=y_tr, tracks=tracks, X_test=X_te, y_test=y_te)
    return X_tr, y_tr, tracks, X_te, y_te


# ------------------------------------------------------------
# 2. Augmentation sur GPU/CPU (pas de flip : les panneaux ont un sens)
# ------------------------------------------------------------
def augmenter(x):
    n = x.shape[0]
    dev = x.device
    ang = (torch.rand(n, device=dev) - 0.5) * 2 * np.deg2rad(15)       # ±15°
    zoom = 1 + (torch.rand(n, device=dev) - 0.5) * 0.3                  # ±15 %
    tx = (torch.rand(n, device=dev) - 0.5) * 0.2                        # ±10 %
    ty = (torch.rand(n, device=dev) - 0.5) * 0.2
    cos, sin = torch.cos(ang) / zoom, torch.sin(ang) / zoom
    theta = torch.stack([torch.stack([cos, -sin, tx], 1),
                         torch.stack([sin, cos, ty], 1)], 1)
    grille = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grille, padding_mode="border", align_corners=False)
    # luminosité / contraste (images très sombres ou surexposées dans GTSRB)
    contraste = 1 + (torch.rand(n, 1, 1, 1, device=dev) - 0.5) * 0.6
    lumi = (torch.rand(n, 1, 1, 1, device=dev) - 0.5) * 0.3
    return ((x - 0.5) * contraste + 0.5 + lumi).clamp(0, 1)


def predire(modele, X, device, batch=512):
    modele.eval()
    sorties = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            xb = torch.from_numpy(X[i:i + batch]).to(device)
            sorties.append(modele(xb).argmax(1).cpu().numpy())
    return np.concatenate(sorties)


# ------------------------------------------------------------
# 3. Entraînement
# ------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    a = ap.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Appareil :", device)

    X, y, tracks, X_test, y_test = donnees()
    tr, va = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0)
                  .split(X, y, groups=tracks))
    print(f"Entraînement : {len(tr)} | Validation : {len(va)} | Test : {len(y_test)}")

    Xtr = torch.from_numpy(X[tr]).to(device)
    ytr = torch.from_numpy(y[tr]).long().to(device)

    modele = SignNet().to(device)
    opt = torch.optim.AdamW(modele.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = (len(tr) + a.batch - 1) // a.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr,
                                                epochs=a.epochs, steps_per_epoch=steps)
    perte = nn.CrossEntropyLoss(label_smoothing=0.1)

    meilleur = -1
    for ep in range(1, a.epochs + 1):
        modele.train()
        t0 = time.time()
        ordre = torch.randperm(len(tr), device=device)
        total = 0.0
        for i in range(0, len(tr), a.batch):
            idx = ordre[i:i + a.batch]
            xb, yb = augmenter(Xtr[idx]), ytr[idx]
            opt.zero_grad()
            l = perte(modele(xb), yb)
            l.backward()
            opt.step()
            sched.step()
            total += l.item() * len(idx)
        acc_va = accuracy_score(y[va], predire(modele, X[va], device)) * 100
        marque = ""
        if acc_va > meilleur:
            meilleur = acc_va
            torch.save(modele.state_dict(), "cnn_best.pt")
            marque = "  *"
        print(f"epoch {ep:>2}/{a.epochs}  perte={total / len(tr):.4f}  "
              f"validation={acc_va:.2f} %  ({time.time() - t0:.0f} s){marque}")

    # --------------------------------------------------------
    # 4. Test : UNE seule évaluation, avec le meilleur modèle sur la validation
    # --------------------------------------------------------
    modele.load_state_dict(torch.load("cnn_best.pt", map_location=device))
    pred = predire(modele, X_test, device)
    print(f"\nMeilleure validation : {meilleur:.2f} %")
    print(f"Accuracy sur le Test : {accuracy_score(y_test, pred) * 100:.2f} %"
          f"   (HOG + SVM RBF : 94.97 %)")
    rapport = classification_report(y_test, pred, output_dict=True, zero_division=0)
    f1 = {int(k): v["f1-score"] for k, v in rapport.items() if k.isdigit()}
    pires = sorted(f1.items(), key=lambda kv: kv[1])[:5]
    print("Pires classes :", ", ".join(f"{c} ({s:.2f})" for c, s in pires))
    print("Modèle sauvegardé : cnn_best.pt")


if __name__ == "__main__":
    main()
