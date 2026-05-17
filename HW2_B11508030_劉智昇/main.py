import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, recall_score, confusion_matrix, roc_auc_score, roc_curve

# 讀取資料
df = pd.read_excel("C:/Users/user/Desktop/ntu/114-1/機器學習/HW2/AcromegalyFeatureSet-1.xlsx", nrows=104)
print(df.shape)
print(df.head())

# 去除非特徵欄位
feature_names = df.drop(columns=["SeqNum", "GroundTruth", "Gender"]).columns.tolist()
X = df.drop(columns=["SeqNum", "GroundTruth", "Gender"]).values
y = df["GroundTruth"].values

# 初始化
loo = LeaveOneOut()
scaler = StandardScaler()
y_true, y_pred, y_prob, k_list = [], [], [], []
selected_features_list = []

# LOOCV
for fold, (train_idx, test_idx) in enumerate(loo.split(X), start=1):
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    # 標準化
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # PCA 降維, 累積達 95%
    pca = PCA(n_components=0.95)
    X_train_pca = pca.fit_transform(X_train)
    X_test_pca = pca.transform(X_test)
    k = pca.n_components_
    k_list.append(k)

    # 找出最重要的特徵
    components = np.abs(pca.components_[:k])
    mean_loading = components.mean(axis=0)
    top_idx = np.argsort(mean_loading)[::-1][:7]  # 前 7 個主要特徵
    top_features = [feature_names[i] for i in top_idx]
    selected_features_list.append(top_features)

    # 建立模型與預測
    model = GaussianNB()
    model.fit(X_train_pca, y_train)
    y_pred_fold = model.predict(X_test_pca)
    y_prob_fold = model.predict_proba(X_test_pca)[:, 1]

    y_true.append(y_test[0])
    y_pred.append(y_pred_fold[0])
    y_prob.append(y_prob_fold[0])

    # 輸出每次迭代結果
    print(f"Fold {fold:03d}: k = {k}, Selected Features = {top_features}")

# 模型評估
y_true = np.array(y_true)
y_pred = np.array(y_pred)
y_prob = np.array(y_prob)

acc = accuracy_score(y_true, y_pred)
sens = recall_score(y_true, y_pred)
tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
spec = tn / (tn + fp)
auc = roc_auc_score(y_true, y_prob)

print("\nPerformance Metrics")
print(f"Accuracy   : {acc:.3f}")
print(f"Sensitivity: {sens:.3f}")
print(f"Specificity: {spec:.3f}")
print(f"AUC        : {auc:.3f}")
print(f"Mean k     : {np.mean(k_list):.2f} ± {np.std(k_list):.2f}")
print(f"Range of k : {min(k_list)} ~ {max(k_list)}")

# 繪製 ROC curve
fpr, tpr, _ = roc_curve(y_true, y_prob)
plt.figure(figsize=(6, 6))
plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Bayesian Decision Model (PCA 95%)")
plt.legend()
plt.grid(True)
plt.show()

# ---------- 結果輸出到 CSV ----------
results = pd.DataFrame({
    "Fold": np.arange(1, len(k_list) + 1),
    "k": k_list,
    "Top_Feature_1": [f[0] for f in selected_features_list],
    "Top_Feature_2": [f[1] for f in selected_features_list],
    "Top_Feature_3": [f[2] for f in selected_features_list],
    "Top_Feature_4": [f[3] for f in selected_features_list],
    "Top_Feature_5": [f[4] for f in selected_features_list],
    "Top_Feature_6": [f[5] for f in selected_features_list],
    "Top_Feature_7": [f[6] for f in selected_features_list],
})
results.to_csv("LOOCV_PCA_SelectedFeatures.csv", index=False)
print("\n已輸出檔案：LOOCV_PCA_SelectedFeatures.csv")
