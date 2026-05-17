import numpy as np
import pandas as pd

from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    roc_auc_score
)

# Load data
df = pd.read_excel(
    "C:/Users/user/Desktop/ntu/114-1/機器學習/HW3/AcromegalyFeatureSet-2.xlsx",
    nrows=104
)

y = df["GroundTruth"].values
X = df.drop(columns=["Gender", "GroundTruth"]).values

# YOU EDIT HERE: C range
C_MIN = 1e-3
C_MAX = 1
NUM_C = 10

C_LIST = np.logspace(
    np.log10(C_MIN),
    np.log10(C_MAX),
    NUM_C
)

# LOO-CV evaluation
def loo_evaluate_svm(C_value, X, y):
    loo = LeaveOneOut()
    probas = []
    y_true = []

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(
            kernel="rbf",
            C=C_value,
            gamma="scale",
            probability=True
        ))
    ])

    for train_idx, test_idx in loo.split(X):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        model.fit(X_train, y_train)
        prob = model.predict_proba(X_test)[0, 1]

        probas.append(prob)
        y_true.append(y_test[0])

    return np.array(y_true), np.array(probas)

# Performance metrics
def compute_metrics(y_true, probas, threshold=0.5):
    y_pred = (probas >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    accuracy = accuracy_score(y_true, y_pred)
    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)
    auc = roc_auc_score(y_true, probas)

    return accuracy, sensitivity, specificity, auc

# Run C sweep
results = []

for C in C_LIST:
    y_true, probas = loo_evaluate_svm(C, X, y)
    acc, sen, spe, auc = compute_metrics(y_true, probas)

    results.append({
        "C": C,
        "Accuracy": acc,
        "Sensitivity": sen,
        "Specificity": spe,
        "AUC": auc
    })

    print(f"C = {C:>6} | AUC = {auc:.4f}")

# Find best C (by AUC)
results_df = pd.DataFrame(results)
best_row = results_df.loc[results_df["AUC"].idxmax()]

print("\n BEST SVM RESULT (by AUC)")
print(f"C = {best_row['C']}")
print(f"Accuracy = {best_row['Accuracy']:.4f}")
print(f"Sensitivity = {best_row['Sensitivity']:.4f}")
print(f"Specificity = {best_row['Specificity']:.4f}")
print(f"AUC = {best_row['AUC']:.4f}")
