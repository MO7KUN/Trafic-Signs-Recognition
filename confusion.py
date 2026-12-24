import numpy as np
import joblib
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from time_cnn import X, y, preds as y_pred_cnn      # reuse the CNN predictions
from paths import FEATURES_HOG, SVM_RBF, CONFUSION_PNG

d = np.load(FEATURES_HOG)
y_test = d["y_test"]

# HOG + PCA(150) + RBF SVM — the 94.97% model
svm = joblib.load(SVM_RBF)
y_pred_svm = svm.predict(d["X_test"])

acc_cnn = (y_pred_cnn == y_test).mean() * 100
acc_svm = (y_pred_svm == y_test).mean() * 100

fig, axes = plt.subplots(1, 2, figsize=(26, 11))
for ax, yp, title, acc in [
    (axes[0], y_pred_cnn, "CNN", acc_cnn),
    (axes[1], y_pred_svm, "HOG + PCA(150) + RBF SVM", acc_svm),
]:
    cm = confusion_matrix(y_test, yp, labels=range(43))
    ConfusionMatrixDisplay(cm, display_labels=range(43)).plot(
        ax=ax, cmap="Blues", colorbar=False, xticks_rotation=90, values_format="d"
    )
    ax.set_title(f"{title} — {acc:.2f} %")
    ax.set_xlabel("Prédiction"); ax.set_ylabel("Vraie classe")

plt.tight_layout()
plt.savefig(CONFUSION_PNG, dpi=150)
print(f"Saved {CONFUSION_PNG}  | CNN {acc_cnn:.2f} %  | SVM {acc_svm:.2f} %")