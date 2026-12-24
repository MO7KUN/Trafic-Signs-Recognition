import time
import numpy as np
import pandas as pd
import cv2
import torch
from cnn_model import charger_modele, preparer_image
from paths import DATA, CNN

df = pd.read_csv(DATA / "Test.csv")
X, y = [], []
for _, row in df.iterrows():
    img = cv2.imread(str(DATA / row["Path"]))                     # BGR
    img = img[int(row["Roi.Y1"]):int(row["Roi.Y2"]),
              int(row["Roi.X1"]):int(row["Roi.X2"])]
    X.append(preparer_image(img))                                  # (3,32,32) RGB 0..1
    y.append(int(row["ClassId"]))

X = torch.tensor(np.stack(X), dtype=torch.float32)                 # (N,3,32,32)
y = np.array(y)

model = charger_modele(CNN, device="cpu")

t0 = time.time()
with torch.no_grad():
    preds = model(X).argmax(1).numpy()
dt = time.time() - t0

acc = (preds == y).mean() * 100
print(f"CNN prediction time (12630 imgs): {dt:.2f} s  ({dt/len(y)*1000:.3f} ms/img)")
print(f"CNN test accuracy: {acc:.2f} %   (expected ~99.51 %)")