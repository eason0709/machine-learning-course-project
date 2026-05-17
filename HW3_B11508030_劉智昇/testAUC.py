import numpy as np
import pandas as pd

from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score

# Load data
df = pd.read_excel(

    # change path
    "C:/Users/user/Desktop/ntu/114-1/機器學習/HW3/AcromegalyFeatureSet-2.xlsx",
    nrows=104
)

y = df["GroundTruth"].values
X = df.drop(columns=["Gender", "GroundTruth"]).values

# Hidden layer candidates (EDIT HERE)
HIDDEN_LAYER_LIST = [
    (i, j)
    for i in range(1, 11)
    for j in range(1, 11)
]

# LOO-CV evaluation for ANN
def evaluate_ann_auc(hidden_layers, X, y):
    loo = LeaveOneOut()
    probas = []
    y_true = []

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", MLPClassifier(
            hidden_layer_sizes=hidden_layers,
            activation="logistic",
            solver="adam",
            max_iter=1000,
            random_state=42
        ))
    ])

    for train_idx, test_idx in loo.split(X):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        model.fit(X_train, y_train)
        prob = model.predict_proba(X_test)[0, 1]

        probas.append(prob)
        y_true.append(y_test[0])

    return roc_auc_score(y_true, probas)

# Run all architectures
results = []

for layers in HIDDEN_LAYER_LIST:
    auc = evaluate_ann_auc(layers, X, y)
    results.append({
        "Hidden layers": str(layers),
        "AUC": auc
    })
    print(f"Hidden layers = {layers}, AUC = {auc:.4f}")

# Sort & display results
results_df = pd.DataFrame(results).sort_values(
    by="Hidden layers", ascending=True
).reset_index(drop=True)

print("\n ANN Architecture Comparison (sorted by AUC)")
print(results_df)