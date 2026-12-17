<div align="center">

# 💓 Classification of Arrhythmia — ECG Data

[![Python](https://img.shields.io/badge/Python-3.7+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](https://jupyter.org/)
[![Dataset](https://img.shields.io/badge/Dataset-UCI%20ML%20Repository-blue?style=for-the-badge)](https://archive.ics.uci.edu/ml/datasets/Arrhythmia)
[![Best Accuracy](https://img.shields.io/badge/Best%20Accuracy-80.22%25-brightgreen?style=for-the-badge)](https://github.com/Manas28-hash/Classification-OF-Arrhythmia-using-ECG-Data)

> Detecting the **presence or absence of cardiac arrhythmia** and classifying it into one of **16 groups** using classical ML algorithms and PCA-based dimensionality reduction on ECG signal data.

</div>

---

## ⚠️ Medical Disclaimer

> **This project is for educational and research purposes only.** It is not a substitute for clinical ECG interpretation or professional medical diagnosis.

---

## 📌 Table of Contents

- [About the Project](#-about-the-project)
- [What is Arrhythmia?](#-what-is-arrhythmia)
- [Dataset](#-dataset)
- [Class Distribution](#-class-distribution)
- [Methodology](#-methodology)
- [Model Performance](#-model-performance)
- [Key Findings](#-key-findings)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [Tech Stack](#-tech-stack)
- [References](#-references)

---

## 🔬 About the Project

ECG (Electrocardiogram) signals are the primary clinical tool for diagnosing heart conditions. Manual interpretation of large ECG datasets is time-consuming and error-prone. This project applies **classical ML algorithms** to automatically distinguish normal ECG readings from arrhythmia subtypes using the well-known UCI Arrhythmia dataset.

A key challenge here is **high dimensionality** — 279 features with only 452 samples. The project explores **PCA** and **random oversampling** to address this.

**What this project covers:**
- Extensive EDA on a heavily imbalanced, high-dimensional tabular dataset
- Handling missing values in ECG signal attributes
- Dimensionality reduction with PCA
- Class imbalance handling with random oversampling
- Training and comparing 6 classifiers with and without PCA

---

## 🫀 What is Arrhythmia?

An **arrhythmia** is an irregular heartbeat — too fast, too slow, or with an irregular pattern. It is detected via ECG, which records the electrical activity of the heart. While a single arrhythmia beat may be harmless, **sustained arrhythmia can be life-threatening**, leading to stroke, heart failure, or cardiac arrest. Early automated classification is a critical tool in preventive cardiology.

---

## 📊 Dataset

| Property | Details |
|----------|---------|
| **Source** | [UCI Machine Learning Repository — Arrhythmia Dataset](https://archive.ics.uci.edu/ml/datasets/Arrhythmia) |
| **Samples** | 452 patient records |
| **Features** | 279 (age, sex, weight, height + ECG signal attributes) |
| **Classes** | 16 (1 Normal + 12 Arrhythmia types + 3 unclassified groups) |
| **Missing Values** | Yes — primarily in the `J` feature column |
| **Challenge** | High dimensionality (279 features, 452 samples), severe class imbalance |

---

## 📋 Class Distribution

| Code | Class | Instances |
|:----:|-------|:---------:|
| 01 | **Normal** | 245 |
| 02 | Ischemic Changes (Coronary Artery Disease) | 44 |
| 03 | Old Anterior Myocardial Infarction | 15 |
| 04 | Old Inferior Myocardial Infarction | 15 |
| 05 | Sinus Tachycardia | 13 |
| 06 | Sinus Bradycardia | 25 |
| 07 | Ventricular Premature Contraction (PVC) | 3 |
| 08 | Supraventricular Premature Contraction | 2 |
| 09 | Left Bundle Branch Block | 9 |
| 10 | Right Bundle Branch Block | 50 |
| 11 | 1° Atrioventricular Block | 0 |
| 12 | 2° Atrioventricular Block | 0 |
| 13 | 3° Atrioventricular Block | 0 |
| 14 | Left Ventricular Hypertrophy | 4 |
| 15 | Atrial Fibrillation or Flutter | 5 |
| 16 | Others (Unclassified) | 22 |
| | **Total** | **452** |

> **Note:** 245 of 452 samples (~54%) are normal. Several arrhythmia classes have very few instances (as low as 2–3), making this a severely imbalanced multi-class problem.

---

## ⚙️ Methodology

The project follows a structured ML pipeline:

```
Raw UCI Data (452 × 279)
        │
        ▼
  Data Preprocessing
  └── Handle missing values (mean imputation)
        │
        ▼
  Exploratory Data Analysis
  ├── Class distribution analysis
  └── Feature distribution plots
        │
        ▼
  Train/Test Split (80/20) and Scaling
        │
        ▼
  Dimensionality Reduction
  └── PCA (retaining 98% variance)
        │
        ▼
  Model Training & Evaluation
  ├── KNN
  ├── Logistic Regression
  ├── Decision Tree
  ├── Linear SVC       ← Joint Best
  ├── Kernelized SVC   ← Joint Best
  └── Random Forest
        │
        ▼
  Evaluation: Accuracy, Recall
```

---

## 📈 Model Performance

Test accuracy, as saved in `results.csv`.

### Without PCA

| Model | Accuracy |
|-------|:--------:|
| KNN Classifier | 64.84% |
| Logistic Regression | 78.02% |
| Decision Tree | 68.13% |
| Linear SVC | 78.02% |
| Kernelized SVC | 79.12% |
| Random Forest | 74.73% |

### With PCA

| Model | Accuracy |
|-------|:--------:|
| KNN Classifier | 64.84% |
| Logistic Regression | 79.12% |
| Decision Tree | 60.44% |
| **Linear SVC** ✅ | **80.22%** |
| **Kernelized SVC** ✅ | **80.22%** |
| Random Forest | 69.23% |

> ✅ **Linear SVC and Kernelized SVC with PCA** achieved the highest test score of **80.22%**.

---

## 🔍 Key Findings

**Effect of PCA:**
- PCA reduces complexity by creating uncorrelated components ranked by explained variance
- It reduces multicollinearity among correlated ECG signal features
- It improved Logistic Regression, Linear SVC and Kernelized SVC slightly, but lowered Decision Tree and Random Forest scores

**Oversampling:**
- Several arrhythmia classes have only 2–5 samples, making it difficult for models to learn their patterns
- The notebooks in `Model/` use `RandomOverSampler`, which duplicates minority-class samples
- Oversampling is applied **before** the train/test split there, so those scores are inflated and are not reported above

---

## 📁 Project Structure

```
Classification-OF-Arrhythmia-using-ECG-Data/
│
├── 📂 Data/
│   └── arrhythmia.csv                # UCI dataset
│
├── 📂 Preprocessing and EDA/
│   ├── Data preprocessing.ipynb      # Missing value handling
│   └── EDA.ipynb                     # Distribution plots and analysis
│
├── 📂 Model/
│   ├── general and pca.ipynb         # Model comparisons with PCA and oversampling
│   └── oversampled and pca.ipynb     # Oversampling + PCA experiments
│
├── 📂 Image/                         # Visualizations
│
├── final with pca.ipynb              # Final consolidated notebook (main entry point)
├── results.csv                       # Model scores
└── README.md                         # You are here
```

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/Manas28-hash/Classification-OF-Arrhythmia-using-ECG-Data.git
cd Classification-OF-Arrhythmia-using-ECG-Data
```

### 2. Set up environment

```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows

pip install pandas numpy scipy matplotlib seaborn scikit-learn imbalanced-learn jupyter
```

### 3. Run the notebooks in order

```bash
# Step 1 — Preprocess the data
jupyter notebook "Preprocessing and EDA/Data preprocessing.ipynb"

# Step 2 — Explore the data
jupyter notebook "Preprocessing and EDA/EDA.ipynb"

# Step 3 — Train and evaluate all models
jupyter notebook "final with pca.ipynb"
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3.7+ |
| ML Library | scikit-learn |
| Imbalance Handling | imbalanced-learn (RandomOverSampler) |
| Dimensionality Reduction | PCA (scikit-learn) |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Notebook | Jupyter |

---

## 📚 References

- [UCI ML Repository — Arrhythmia Dataset](https://archive.ics.uci.edu/ml/datasets/Arrhythmia)
- Guvenir, H.A., et al. (1997). *A Supervised Machine Learning Algorithm for Arrhythmia Analysis.* Computers in Cardiology.
- [imbalanced-learn Over-sampling Documentation](https://imbalanced-learn.org/stable/over_sampling.html)
- [scikit-learn PCA Documentation](https://scikit-learn.org/stable/modules/decomposition.html#pca)

---

<div align="center">

Maintained by [Manas28-hash](https://github.com/Manas28-hash)

⭐ Star this repo if it helped you!

</div>
