# 機器學習作業彙整：肢端肥大症分類模型分析

本 repository 用來集中保存三份機器學習作業，主題皆與 **肢端肥大症（Acromegaly）資料分類** 有關。  
專案使用同一類型的臉部幾何特徵資料集，透過不同模型與評估方法進行分類實驗，包含高斯貝氏分類器、PCA 降維、Logistic Regression、ANN 與 SVM 等方法。

## 目錄

- [專案簡介](#專案簡介)
- [建議 repository 結構](#建議-repository-結構)
- [三份作業內容](#三份作業內容)
  - [HW1：高斯貝氏分類與特徵選取](#hw1高斯貝氏分類與特徵選取)
  - [HW2：PCA 降維與貝氏分類](#hw2pca-降維與貝氏分類)
  - [HW3：Logistic Regression、ANN 與 SVM 比較](#hw3logistic-regressionann-與-svm-比較)
- [使用技術](#使用技術)
- [安裝環境](#安裝環境)
- [執行方式](#執行方式)
- [GitHub 上傳方式](#github-上傳方式)
- [注意事項](#注意事項)
- [作者](#作者)

## 專案簡介

本專案整理三次機器學習作業，主要目標是使用臉部特徵資料判斷受試者是否為肢端肥大症患者。  
資料集中包含多個臉部幾何特徵欄位，例如鼻部、嘴唇、臉部長寬與表面特徵等，並以 `GroundTruth` 作為分類標籤。

三份作業皆採用小樣本資料，因此多數模型使用 **Leave-One-Out Cross Validation（LOOCV）** 進行評估，藉此讓每一筆資料都能輪流作為測試資料，取得較完整的模型表現。

## 建議 repository 結構

如果要把三個作業放在同一個 GitHub repository，建議使用以下資料夾結構：

```text
machine-learning-homeworks/
├── README.md
├── HW1_B11508030_劉智昇/
│   ├── main.py
│   ├── AcromegalyFeatureSet.xlsx
│   └── HW1_B11508030_劉智昇.pdf
├── HW2_B11508030_劉智昇/
│   ├── main.py
│   ├── main2.py
│   ├── AcromegalyFeatureSet-1.xlsx
│   ├── LOOCV_PCA_SelectedFeatures.csv
│   ├── Figure_1.png
│   ├── Figure_2.png
│   ├── Figure_3.png
│   └── HW2_B11508030_劉智昇.pdf
└── HW3_B11508030_劉智昇/
    ├── main.py
    ├── testAUC.py
    ├── testSVMvalueC.py
    ├── AcromegalyFeatureSet-2.xlsx
    ├── ANN AUC.xlsx
    ├── model performance.xlsx
    └── HW3_B11508030_劉智昇.pdf
```

這樣做的好處是：

1. 三份作業都放在同一個 repository 裡，方便統一管理。
2. 每份作業各自獨立成資料夾，避免檔名互相衝突。
3. 根目錄只放一份共用的 `README.md`，作為整個專案的總說明。
4. GitHub 進入 repository 後會自動顯示根目錄的 `README.md`。

## 三份作業內容

### HW1：高斯貝氏分類與特徵選取

HW1 使用 **Multivariate Gaussian Bayesian Classifier** 進行二元分類，並搭配 **Forward Feature Selection** 選取重要特徵。

主要流程：

1. 讀取 `AcromegalyFeatureSet.xlsx`
2. 移除非特徵欄位，例如 `SeqNum`、`Gender`、`GroundTruth`
3. 將 `GroundTruth` 轉換為 0/1 標籤
4. 使用 LOOCV 進行模型驗證
5. 在每一折訓練資料中執行 forward feature selection
6. 使用高斯貝氏模型計算測試資料屬於患者類別的機率
7. 計算 Accuracy、Sensitivity、Specificity、AUC
8. 繪製 ROC curve 與二維高斯貝氏決策邊界

HW1 報告中的主要結果：

| 指標 | 數值 |
|---|---:|
| Accuracy | 0.883 |
| Sensitivity | 0.854 |
| Specificity | 0.903 |
| AUC | 0.952 |

最常被選取的特徵包含：

- `NasoFacialA`
- `LVermilionH`
- `LFaceH`

其中最終用於二維高斯貝氏模型展示的兩個特徵為：

- `NasoFacialA`
- `LVermilionH`

### HW2：PCA 降維與貝氏分類

HW2 主要使用 **Principal Component Analysis（PCA）** 進行降維，並以 **Gaussian Naive Bayes** 建立分類模型。

主要流程：

1. 讀取 `AcromegalyFeatureSet-1.xlsx`
2. 移除 `SeqNum`、`GroundTruth`、`Gender`
3. 對特徵進行標準化
4. 使用 PCA 保留累積解釋變異量達 95% 的主成分
5. 使用 Gaussian Naive Bayes 進行分類
6. 以 LOOCV 評估模型表現
7. 輸出每一折使用的主成分數與主要特徵至 `LOOCV_PCA_SelectedFeatures.csv`
8. 繪製 ROC curve、特徵值圖與 PCA 二維決策邊界

HW2 報告中的主要結果：

| 指標 | 數值 |
|---|---:|
| Accuracy | 0.864 |
| Sensitivity | 0.805 |
| Specificity | 0.903 |
| AUC | 0.910 |
| Mean k | 7.00 ± 0.00 |
| Range of k | 7 ~ 7 |

PCA 分析中，前五大 eigenvalues 為：

| 排名 | Eigenvalue |
|---|---:|
| 1 | 9.7651 |
| 2 | 4.0971 |
| 3 | 1.9079 |
| 4 | 1.0725 |
| 5 | 0.9143 |

常見重要特徵包含：

- `NasoFacialA`
- `LipD`
- `MouthW`
- `UVermilionC`
- `UVermilionH`
- `NoseVol`
- `NoseSurfA`

### HW3：Logistic Regression、ANN 與 SVM 比較

HW3 比較三種分類模型：

1. Logistic Discrimination Function / Logistic Regression
2. Artificial Neural Network（ANN）
3. Support Vector Machine（SVM）

主要流程：

1. 讀取 `AcromegalyFeatureSet-2.xlsx`
2. 移除 `Gender` 與 `GroundTruth`
3. 將其餘臉部幾何特徵作為輸入資料
4. 使用 LOOCV 評估各模型
5. 輸出每筆測試資料的預測機率
6. 計算 Accuracy、Sensitivity、Specificity、AUC
7. 繪製不同模型的 ROC curve
8. 使用 `testAUC.py` 測試 ANN 隱藏層組合
9. 使用 `testSVMvalueC.py` 測試 SVM 的 C 參數

HW3 報告中的主要結果：

| 模型 | Accuracy | Sensitivity | Specificity | AUC |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.913 | 0.878 | 0.935 | 0.961 |
| ANN | 0.913 | 0.878 | 0.935 | 0.945 |
| SVM | 0.883 | 0.829 | 0.919 | 0.928 |

整體而言，Logistic Regression 在本資料集上表現最佳。  
原因可能是資料特徵在標準化後具有良好的近似線性可分性，而 Logistic Regression 模型複雜度較低，在小樣本資料下較不容易過度擬合。

## 使用技術

本專案主要使用：

- Python
- pandas
- numpy
- matplotlib
- scikit-learn
- scipy
- openpyxl

使用到的機器學習與統計方法包含：

- Leave-One-Out Cross Validation（LOOCV）
- Forward Feature Selection
- Multivariate Gaussian Bayesian Classifier
- Gaussian Naive Bayes
- PCA
- Logistic Regression
- Artificial Neural Network
- Support Vector Machine
- ROC Curve
- AUC
- Accuracy
- Sensitivity
- Specificity

## 安裝環境

建議使用 Python 3.9 以上版本。

可以先建立虛擬環境：

```bash
python -m venv .venv
```

啟動虛擬環境：

Windows：

```bash
.venv\Scripts\activate
```

macOS / Linux：

```bash
source .venv/bin/activate
```

安裝套件：

```bash
pip install pandas numpy matplotlib scikit-learn scipy openpyxl
```

也可以建立 `requirements.txt`：

```txt
pandas
numpy
matplotlib
scikit-learn
scipy
openpyxl
```

再執行：

```bash
pip install -r requirements.txt
```

## 執行方式

### 執行 HW1

進入 HW1 資料夾：

```bash
cd HW1_B11508030_劉智昇
```

執行程式：

```bash
python main.py
```

注意：程式中的資料路徑原本是本機絕對路徑，例如：

```python
path = "C:/Users/user/Desktop/ntu/114-1/機器學習/HW1/AcromegalyFeatureSet.xlsx"
```

上傳到 GitHub 後，建議改成相對路徑：

```python
path = "AcromegalyFeatureSet.xlsx"
```

### 執行 HW2

進入 HW2 資料夾：

```bash
cd HW2_B11508030_劉智昇
```

執行主要模型：

```bash
python main.py
```

執行 PCA 視覺化與二維決策邊界：

```bash
python main2.py
```

建議將程式中的資料路徑改成：

```python
df = pd.read_excel("AcromegalyFeatureSet-1.xlsx", nrows=104)
```

### 執行 HW3

進入 HW3 資料夾：

```bash
cd HW3_B11508030_劉智昇
```

執行三種模型比較：

```bash
python main.py
```

測試 ANN 隱藏層架構：

```bash
python testAUC.py
```

測試 SVM 的 C 參數：

```bash
python testSVMvalueC.py
```

建議將程式中的資料路徑改成：

```python
df = pd.read_excel("AcromegalyFeatureSet-2.xlsx", nrows=104)
```

## GitHub 上傳方式

### 方法一：使用 GitHub 網頁版上傳

這是最簡單的方式，適合第一次上傳作業。

1. 登入 GitHub。
2. 點右上角 `+`。
3. 選擇 `New repository`。
4. Repository name 可輸入：

```text
machine-learning-homeworks
```

5. 選擇 `Public` 或 `Private`。
6. 不要勾選 `Add a README file`，因為你會自己上傳這份 README。
7. 點選 `Create repository`。
8. 建立完成後，點選 `Add file` → `Upload files`。
9. 將整理好的資料夾與 `README.md` 拖曳上傳。
10. 在 commit message 輸入：

```text
Initial commit: add machine learning homework projects
```

11. 點選 `Commit changes`。

完成後，三份作業就會存在同一個 repository 中，並共用根目錄的 `README.md`。

### 方法二：使用 Git 指令上傳

先在電腦建立專案資料夾：

```bash
mkdir machine-learning-homeworks
cd machine-learning-homeworks
```

把三個作業資料夾與 `README.md` 放進去：

```text
machine-learning-homeworks/
├── README.md
├── HW1_B11508030_劉智昇/
├── HW2_B11508030_劉智昇/
└── HW3_B11508030_劉智昇/
```

初始化 Git：

```bash
git init
```

加入所有檔案：

```bash
git add .
```

建立第一次 commit：

```bash
git commit -m "Initial commit: add three machine learning homework projects"
```

到 GitHub 建立一個空的 repository 後，複製 GitHub 提供的遠端網址，執行：

```bash
git remote add origin https://github.com/你的帳號/machine-learning-homeworks.git
git branch -M main
git push -u origin main
```

請將 `你的帳號` 改成你的 GitHub 使用者名稱。

## 注意事項

1. **資料路徑需要改成相對路徑**  
   原始程式使用的是本機絕對路徑，上傳 GitHub 後別人無法直接執行。建議改成與 Python 檔案同層的相對路徑。

2. **三份作業要放在不同資料夾**  
   因為三份作業都有 `main.py`，如果全部放在同一層會互相覆蓋，因此建議用 `HW1_B11508030_劉智昇`、`HW2_B11508030_劉智昇`、`HW3_B11508030_劉智昇` 分開存放。

3. **GitHub 只會自動顯示根目錄 README.md**  
   你想共用一份 README 的話，只要在 repository 根目錄放一個 `README.md` 即可。

4. **檔案名稱可保留中文，但建議避免空白**  
   中文檔名 GitHub 可以支援，但若要在不同作業系統執行，英文檔名或底線命名會更穩定。

5. **大型資料或敏感資料不要上傳**  
   若資料集涉及隱私或未授權公開，建議不要放到 public repository。

## 作者

- 劉智昇
- 學號：B11508030

## License

本專案主要作為課程作業整理與學習用途。  
若需公開使用資料集、程式或報告內容，請先確認課程規範與資料授權。
