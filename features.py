import os
import cv2
import numpy as np
import pandas as pd
from skimage.feature import hog
from skimage import exposure
from paths import DATA, FEATURES_HOG

PPC = (4, 4)          # taille des cellules HOG
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))


def pretraiter(img, x1=None, y1=None, x2=None, y2=None):
    """(ROI) -> 32x32 -> gris -> CLAHE. Le ROI est optionnel (utile pour la vidéo)."""
    if x1 is not None:
        img = img[y1:y2 + 1, x1:x2 + 1]
    small = cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return clahe.apply(gray)


def hog_features(gray):
    return hog(gray, orientations=9, pixels_per_cell=PPC,
               cells_per_block=(2, 2), block_norm="L2-Hys")


def extraire(csv_name):
    df = pd.read_csv(DATA / csv_name)
    X, y = [], []
    for _, r in df.iterrows():
        img = cv2.imread(str(DATA / r["Path"]))
        img = pretraiter(img)
        X.append(hog_features(img))
        y.append(int(r["ClassId"]))
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64)


if __name__ == "__main__":
    print("Extraction HOG du Train...")
    X_train, y_train = extraire("Train.csv")
    print("Extraction HOG du Test...")
    X_test, y_test = extraire("Test.csv")
    np.savez(FEATURES_HOG, X_train=X_train, y_train=y_train,
             X_test=X_test, y_test=y_test)
    print("Sauvegardé :", FEATURES_HOG)
    print(f"X_train : {X_train.shape} | X_test : {X_test.shape}")