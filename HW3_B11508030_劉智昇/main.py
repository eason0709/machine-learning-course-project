import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve
)
# Load data
df = pd.read_excel(

    # change path
    "C:/Users/user/Desktop/ntu/114-1/機器學習/HW3/AcromegalyFeatureSet-2.xlsx",
    nrows=104
)

# Ground truth
y = df["GroundTruth"].values

# Features (exclude Gender & GroundTruth)
X = df.drop(columns=["Gender", "GroundTruth"]).values

# Define models:
# Logistic Discrimination Function
logistic_model = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(
        penalty="l2",
        solver="liblinear",
        max_iter=1000
    ))
])

# Artificial Neural Network
ann_model = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", MLPClassifier(

        # decide hidden layer neurons by testAUC.py
        hidden_layer_sizes=(5, 3),
        activation="logistic",
        solver="adam",
        max_iter=1000,
        random_state=42
    ))
])

# Support Vector Machine
svm_model = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", SVC(
        kernel="rbf",
        C=0.464,
        gamma="scale",
        probability=True
    ))
])

# Leave-One-Out evaluation function
def loo_evaluate(model, X, y):
    loo = LeaveOneOut()
    probas = []
    y_true = []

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

# Run models
y_log, p_log = loo_evaluate(logistic_model, X, y)
y_ann, p_ann = loo_evaluate(ann_model, X, y)
y_svm, p_svm = loo_evaluate(svm_model, X, y)

log_metrics = compute_metrics(y_log, p_log)
ann_metrics = compute_metrics(y_ann, p_ann)
svm_metrics = compute_metrics(y_svm, p_svm)

# ROC curve
def plot_roc(y_true, probas, label):
    fpr, tpr, _ = roc_curve(y_true, probas)
    auc = roc_auc_score(y_true, probas)
    plt.plot(fpr, tpr, label=f"{label} (AUC={auc:.3f})")

plt.figure(figsize=(6,6))
plot_roc(y_log, p_log, "Logistic")
plot_roc(y_ann, p_ann, "ANN")
plot_roc(y_svm, p_svm, "SVM")

plt.plot([0, 1], [0, 1], "k--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve (Leave-One-Out CV)")
plt.legend()
plt.grid()
plt.show()

# Summary table
results = pd.DataFrame({
    "Model": ["Logistic", "ANN", "SVM"],
    "Accuracy": [log_metrics[0], ann_metrics[0], svm_metrics[0]],
    "Sensitivity": [log_metrics[1], ann_metrics[1], svm_metrics[1]],
    "Specificity": [log_metrics[2], ann_metrics[2], svm_metrics[2]],
    "AUC": [log_metrics[3], ann_metrics[3], svm_metrics[3]]
})
print(results)