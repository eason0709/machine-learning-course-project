import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
from collections import Counter, defaultdict

# === 1. 讀取資料 ===
path = "C:/Users/user/Desktop/ntu/114-1/機器學習/HW1/AcromegalyFeatureSet.xlsx"
df = pd.read_excel(path)
df.columns = [c.strip() for c in df.columns]

# GroundTruth 欄位標準化（轉成 0/1）
df['GroundTruth'] = df['GroundTruth'].map({'0: control': 0, '1: patient': 1}).fillna(df['GroundTruth']).astype(float)
df = df.dropna().copy()

# 特徵欄位
feature_cols = [c for c in df.columns if c not in ['SeqNum', 'Gender', 'GroundTruth']]
X = df[feature_cols].values.astype(float)
y = df['GroundTruth'].astype(int).values
N, d = X.shape
print(f"資料筆數={N}, 特徵數={d}")

# === 2. 多變量高斯貝氏分類器 ===
def fit_gaussian_bayes(X_train, y_train, feat_idx, reg=1e-6):
    params = {}
    for cls in [0, 1]:
        Xc = X_train[y_train == cls][:, feat_idx]
        mu = Xc.mean(axis=0)
        cov = np.cov(Xc, rowvar=False)
        cov = np.atleast_2d(cov) + reg * np.eye(len(feat_idx))
        params[cls] = (mu, cov)
    p0 = np.mean(y_train == 0)
    p1 = 1 - p0
    return params, (p0, p1)

def mvn_pdf(x, mu, cov):
    x = np.atleast_2d(x)
    d = cov.shape[0]
    inv = np.linalg.pinv(cov)
    det = np.linalg.det(cov + 1e-12 * np.eye(d))
    norm = np.sqrt((2 * np.pi) ** d * max(det, 1e-300))
    diff = x - mu
    expo = -0.5 * np.sum(diff @ inv * diff, axis=1)
    return np.exp(expo) / norm

def predict_proba(params, priors, X_eval, feat_idx):
    mu0, cov0 = params[0]
    mu1, cov1 = params[1]
    p0, p1 = priors
    x = X_eval[:, feat_idx]
    L0 = mvn_pdf(x, mu0, cov0) * p0
    L1 = mvn_pdf(x, mu1, cov1) * p1
    return L1 / (L0 + L1 + 1e-300)

# === 3. 前向特徵選取（無 0.003 閾值） ===
def forward_select(X_train, y_train, candidate_idx, max_feats=8):
    selected = []
    remaining = set(candidate_idx)
    best_auc = 0.5

    while remaining and len(selected) < max_feats:
        trial = []
        for j in remaining:
            feats = selected + [j]
            params, priors = fit_gaussian_bayes(X_train, y_train, feats)
            probs = predict_proba(params, priors, X_train, feats)
            auc = roc_auc_score(y_train, probs)
            trial.append((auc, j))
        trial.sort(reverse=True)
        top_auc, top_j = trial[0]

        # 若 AUC 沒提升，也仍繼續直到達 max_feats
        if top_auc > best_auc:
            selected.append(top_j)
            best_auc = top_auc
        else:
            break
        remaining.remove(top_j)
    return selected

# === 4. LOOCV 主流程 ===
all_probs = np.zeros(N)
selected_feature_sets = []
candidate_idx = list(range(d))

for i in range(N):
    tr_mask = np.ones(N, dtype=bool)
    tr_mask[i] = False
    X_tr, y_tr = X[tr_mask], y[tr_mask]
    X_te = X[~tr_mask]
    sel = forward_select(X_tr, y_tr, candidate_idx, max_feats=min(8, d))
    if len(sel) == 0:
        sel = [0]
    selected_feature_sets.append(sel)
    params, priors = fit_gaussian_bayes(X_tr, y_tr, sel)
    all_probs[i] = predict_proba(params, priors, X_te, sel)[0]

# === 5. 效能計算 ===
y_pred = (all_probs >= 0.5).astype(int)
acc = accuracy_score(y, y_pred)
tn, fp, fn, tp = confusion_matrix(y, y_pred).ravel()
sensitivity = tp / (tp + fn)
specificity = tn / (tn + fp)
auc = roc_auc_score(y, all_probs)

print(f"Accuracy={acc:.3f}")
print(f"Sensitivity={sensitivity:.3f}")
print(f"Specificity={specificity:.3f}")
print(f"AUC={auc:.3f}")

# === 6. 特徵統計 ===
cnt = Counter()
ranks_sum = defaultdict(int)
for feats in selected_feature_sets:
    for r, j in enumerate(feats):
        cnt[j] += 1
        ranks_sum[j] += (r + 1)

items = list(cnt.items())
items.sort(key=lambda kv: (-kv[1], ranks_sum[kv[0]] / kv[1]))

print("\n=== 最終被選出的特徵統計 ===")
print("特徵名稱\t\t被選次數")
for feat_idx, count in items:
    print(f"{feature_cols[feat_idx]:<20}\t{count}")

top2_idx = [items[0][0], items[1][0]]
top2_names = [feature_cols[i] for i in top2_idx]
print("\n前兩個最常被選特徵：", top2_names)

# === 7. ROC 曲線 ===
fpr, tpr, thr = roc_curve(y, all_probs)
plt.plot(fpr, tpr, label=f"AUC={auc:.3f}")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve (LOOCV)")
plt.legend()
plt.tight_layout()
plt.savefig("roc_curve.png")
plt.show()

# === 8. 以「全部資料 + 最常被選兩特徵」建立二維高斯貝氏模型，並繪圖 ===
# 需要：前文已得到 top2_idx, top2_names，且已定義 fit_gaussian_bayes, mvn_pdf

# 1) 用全部資料，在 top-2 特徵子空間上擬合兩類別的高斯參數
params2d, priors2d = fit_gaussian_bayes(X, y, top2_idx)
(mu0, cov0) = params2d[0]
(mu1, cov1) = params2d[1]
(p0, p1) = priors2d

# 2) 建立繪圖網格（只在 top-2 特徵的二維平面）
x1 = X[:, top2_idx[0]]
x2 = X[:, top2_idx[1]]

# 給邊界留一點 margin
m1 = 0.05 * (x1.max() - x1.min() + 1e-9)
m2 = 0.05 * (x2.max() - x2.min() + 1e-9)
gx = np.linspace(x1.min() - m1, x1.max() + m1, 300)
gy = np.linspace(x2.min() - m2, x2.max() + m2, 300)
XX, YY = np.meshgrid(gx, gy)
grid = np.column_stack([XX.ravel(), YY.ravel()])

# 3) 計算各類的密度與後驗
D0 = mvn_pdf(grid, mu0, cov0).reshape(YY.shape)  # p(x | y=0)
D1 = mvn_pdf(grid, mu1, cov1).reshape(YY.shape)  # p(x | y=1)
L0 = D0 * p0
L1 = D1 * p1
POST = L1 / (L0 + L1 + 1e-300)  # 後驗 P(y=1 | x)

# 4) 作圖：
plt.figure(figsize=(7, 6))

# (a) 散佈圖：兩類用不同符號（題目建議：+ 與 ○）
mask1 = (y == 1)
mask0 = (y == 0)
plt.plot(x1[mask1], x2[mask1], '+', label='Class 1 (patient)')
plt.plot(x1[mask0], x2[mask0], 'o', markersize=3, label='Class 0 (control)')

# (b) 各類別的「等機率密度等高線」(contour of p(x|y=c))
# 使用不同線型表示兩類：class 0 -> 虛線, class 1 -> 實線
levels0 = np.linspace(np.min(D0), np.max(D0), 6)[1:-1]
levels1 = np.linspace(np.min(D1), np.max(D1), 6)[1:-1]
plt.contour(XX, YY, D0, levels=levels0, linestyles='dashed', colors='blue', alpha=0.7)
plt.contour(XX, YY, D1, levels=levels1, linestyles='solid', colors='red', alpha=0.7)

# (c) 決策邊界：posterior = 0.5 等高線
CS = plt.contour(XX, YY, POST, levels=[0.5], linewidths=2, colors='black')
plt.clabel(CS, fmt="Decision boundary", inline=True, fontsize=8)

# 軸標、標題、圖例
plt.xlabel(top2_names[0])
plt.ylabel(top2_names[1])
plt.title("Bivariate Gaussian Bayes (Top-2 features)\nScatter, density contours, and decision boundary")
plt.legend(loc='best')
plt.tight_layout()
plt.savefig("bivariate_gaussian_decision.png", dpi=150)
plt.show()
