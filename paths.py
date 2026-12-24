# paths.py
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "gtsrb"
RES = ROOT / "results"
RES.mkdir(exist_ok=True)

FEATURES_HOG     = RES / "features_hog.npz"
FEATURES_COULEUR = RES / "features_couleur.npz"
IMAGES_CACHE     = RES / "images_32.npz"
SVM_LINEAIRE     = RES / "svm_lineaire.joblib"
SVM_RBF          = RES / "svm_rbf.joblib"
SVM_RBF_OPT      = RES / "svm_rbf_optimise.joblib"
SVM_VIDEO        = RES / "svm_video.joblib"
SVM_COULEUR      = RES / "svm_hog_couleur.joblib"
RF               = RES / "random_forest.joblib"
CNN              = RES / "cnn_best.pt"
CONFUSION_PNG    = RES / "confusion_matrices.png"
CONFUSION_SVM_LINEAIRE = RES / "confusion_svm_lineaire.png"
BEST_JOBLIB      = RES / "best.joblib"
CONFUSION_MEILLEUR_MODELE = RES / "confusion_meilleur_modele.png"
DISTRIBUTION_PNG     = RES / "distribution_classes.png"
EXEMPLES_ROI_PNG     = RES / "exemples_roi.png"
AVANT_APRES_PNG      = RES / "avant_apres_pretraitement.png"
VISU_HOG_PNG         = RES / "visualisation_hog.png"
CONFUSION_GTSRB_HOG_SVM = RES / "confusion_matrix.png"