import time
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")          # pas de fenêtre GUI (WSL sans serveur X)
import matplotlib.pyplot as plt
from sklearn.svm import LinearSVC
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)
from paths import FEATURES_HOG, SVM_LINEAIRE, CONFUSION_SVM_LINEAIRE

d = np.load(FEATURES_HOG)
X_train, y_train = d["X_train"], d["y_train"]
X_test, y_test = d["X_test"], d["y_test"]

# ------------------------------------------------------------
# 1. Entraînement
# ------------------------------------------------------------
clf = LinearSVC(C=1.0, max_iter=5000)
t0 = time.time()
clf.fit(X_train, y_train)
print(f"Entraînement : {time.time() - t0:.1f} s")

# ------------------------------------------------------------
# 2. Évaluation sur le Test
# ------------------------------------------------------------
pred = clf.predict(X_test)
print(f"\nAccuracy sur le Test : {accuracy_score(y_test, pred) * 100:.2f} %")

rapport = classification_report(y_test, pred, output_dict=True, zero_division=0)
par_classe = {int(k): v["f1-score"] for k, v in rapport.items() if k.isdigit()}
pires = sorted(par_classe.items(), key=lambda kv: kv[1])[:5]
print("\nLes 5 classes les moins bien reconnues (F1-score) :")
for c, f1 in pires:
    print(f"  classe {c:>2} : {f1:.3f}")

# ------------------------------------------------------------
# 3. Matrice de confusion
# ------------------------------------------------------------
cm = confusion_matrix(y_test, pred)
fig, ax = plt.subplots(figsize=(11, 10))
ConfusionMatrixDisplay(cm).plot(ax=ax, include_values=False, cmap="Blues", colorbar=True)
ax.set_title("Matrice de confusion - HOG + SVM linéaire")
plt.tight_layout()
plt.savefig(CONFUSION_SVM_LINEAIRE, dpi=120)

# ------------------------------------------------------------
# 4. Sauvegarde du modèle
# ------------------------------------------------------------
joblib.dump(clf, SVM_LINEAIRE)
print("\nModèle sauvegardé :", SVM_LINEAIRE)