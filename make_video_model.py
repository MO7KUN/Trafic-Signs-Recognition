import numpy as np, joblib
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from paths import FEATURES_HOG, SVM_VIDEO

print("Chargement des features...")
d = np.load(FEATURES_HOG)

print("Entraînement PCA(150) + SVM RBF (probability=True)...")
m = Pipeline([
    ("pca", PCA(n_components=150, random_state=0)),
    ("svm", SVC(kernel="rbf", C=10, gamma="scale", probability=True,
                cache_size=1000, random_state=0)),
])
m.fit(d["X_train"], d["y_train"])
joblib.dump(m, SVM_VIDEO)
print("Sauvegardé :", SVM_VIDEO)