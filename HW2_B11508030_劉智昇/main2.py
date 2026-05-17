import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.naive_bayes import GaussianNB
from matplotlib.colors import ListedColormap

# 讀取資料
df = pd.read_excel("C:/Users/user/Desktop/ntu/114-1/機器學習/HW2/AcromegalyFeatureSet-1.xlsx", nrows=104)

# 把 Gender 欄位轉成純數值（取開頭數字）
df["Gender"] = df["Gender"].astype(str).str.extract("(\d+)").astype(float)

# GroundTruth 為標籤 y，SeqNum 為編號要排除
y = df["GroundTruth"].values
X = df.drop(columns=["SeqNum", "GroundTruth"]).values

# 標準化
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# PCA
pca = PCA()
X_pca = pca.fit_transform(X_scaled)

# 繪製特徵值與解釋變異比例
eigenvalues = pca.explained_variance_
explained_ratio = pca.explained_variance_ratio_

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(np.arange(1, len(eigenvalues) + 1), eigenvalues, "o-", color="blue")
plt.title("Eigenvalues in Descending Order")
plt.xlabel("Index")
plt.ylabel("Eigenvalue")

plt.subplot(1, 2, 2)
plt.plot(np.arange(1, len(eigenvalues) + 1),
         np.cumsum(explained_ratio), "o-", color="orange")
plt.title("Proportion of the Variance")
plt.xlabel("Number of Principal Components (m)")
plt.ylabel("Cumulative Explained Variance Ratio")
plt.tight_layout()
plt.show()

# 顯示前五大特徵值
print("Top 5 eigenvalues:")
for i, val in enumerate(eigenvalues[:5], 1):
    print(f"{i}: {val:.4f}")

# 投影至 PC1、PC2
X_2d = X_pca[:, :2]

# 建立二維 Gaussian 貝氏模型
model = GaussianNB()
model.fit(X_2d, y)

# 畫出散點圖、等高線與決策邊界
plt.figure(figsize=(8, 6))

# 建立網格
x_min, x_max = X_2d[:, 0].min() - 1, X_2d[:, 0].max() + 1
y_min, y_max = X_2d[:, 1].min() - 1, X_2d[:, 1].max() + 1
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300),
                     np.linspace(y_min, y_max, 300))

Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

# 類別色塊與決策邊界
cmap_background = ListedColormap(["#FFCCCC", "#CCCCFF"])
plt.contourf(xx, yy, Z, alpha=0.3, cmap=cmap_background)

# 等高線（每一類別的機率分布）
for i, cls in enumerate(np.unique(y)):
    mean = model.theta_[i]
    cov = np.diag(model.var_[i])
    rv = np.random.multivariate_normal(mean, cov, 1000)
    plt.tricontour(rv[:, 0], rv[:, 1],
                   model.predict_proba(rv)[:, i],
                   levels=5, colors=["red" if cls == 1 else "blue"], alpha=0.4)

# 散點圖
plt.scatter(X_2d[y == 0, 0], X_2d[y == 0, 1],
            marker="o", label="Class 0", edgecolor="k")
plt.scatter(X_2d[y == 1, 0], X_2d[y == 1, 1],
            marker="+", label="Class 1", c="black")

plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("2D PCA Projection with Gaussian Bayesian Decision Boundary")
plt.legend()
plt.show()