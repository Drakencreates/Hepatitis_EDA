# 🧬 Hepatitis Dataset — EDA & Data Preprocessing

A Python-based **Exploratory Data Analysis (EDA) and Data Preprocessing project** performed on a Hepatitis dataset. The project focuses on understanding the dataset, identifying data-quality issues, cleaning the data, analyzing numerical and categorical variables, and generating an automated EDA report.

## 📌 Project Overview

The objective of this project is to perform a complete EDA workflow on a Hepatitis dataset and prepare the data for future Machine Learning applications.

The project covers:

* Dataset loading and exploration
* Data type identification and conversion
* Missing-value detection and treatment
* Duplicate detection and removal
* Numerical outlier detection using the IQR method
* Outlier treatment using IQR-based capping
* Categorical variable analysis
* Statistical analysis
* Automated EDA report generation

## 📊 Dataset

* **Records:** 155
* **Features:** 21
* **Numerical features:** 7
* **Categorical features:** 14
* **Duplicate rows after cleaning:** 0
* **Missing values after cleaning:** 0

The dataset contains demographic, clinical, laboratory, and diagnostic-related attributes.

## 🛠️ Technologies Used

* **Python**
* **Pandas**
* **NumPy**
* **KaggleHub**
* **YData Profiling**
* **Matplotlib / Visualization tools** *(if added later)*

## 🧹 Data Preprocessing

### Missing Values

The dataset contained missing values represented by `?`.

These were converted to `NaN`:

```python
df = df.replace('?', np.nan)
```

Missing values were then handled using:

* **Mode** → categorical variables
* **Median** → numerical variables

### Duplicate Handling

Duplicate rows were identified using:

```python
df.duplicated()
```

and removed using:

```python
df.drop_duplicates()
```

### Outlier Detection

Numerical outliers were detected using the **Interquartile Range (IQR)** method:

```text
IQR = Q3 - Q1

Lower Limit = Q1 - 1.5 × IQR
Upper Limit = Q3 + 1.5 × IQR
```

Instead of deleting patient records, extreme numerical values were capped using:

```python
df[col] = df[col].clip(
    lower=lower_limit,
    upper=upper_limit
)
```

## 🔎 Exploratory Data Analysis

The analysis includes:

* Dataset shape and structure
* Data types
* Statistical summaries
* Missing-value analysis
* Duplicate analysis
* Numerical feature analysis
* Categorical frequency analysis
* Unique-value analysis
* Correlation analysis
* Data-quality alerts

## 📈 Automated EDA Report

An interactive EDA report was generated using **YData Profiling**.

The report provides:

* Dataset overview
* Variable statistics
* Distributions
* Missing-value information
* Correlations
* Variable interactions
* Categorical frequency distributions
* Data-quality alerts

The generated report is available in:

```text
hepatitis_eda_report.html
```

## 📁 Project Structure

```text
Hepatitis-EDA/
│
├── EDA.py
├── hepatitis_eda_report.html
├── README.md
├── requirements.txt
└── .gitignore
```

## 🚀 Future Work

The cleaned dataset can be used for further Machine Learning experiments, including:

* Feature engineering
* Feature selection
* Train-test splitting
* Classification models
* Logistic Regression
* Decision Tree
* Random Forest
* KNN
* SVM
* Model evaluation and comparison

## 🎯 Learning Outcomes

Through this project, I practiced:

* Python-based data analysis
* Pandas and NumPy
* Data cleaning
* Missing-value handling
* Outlier detection
* Categorical data analysis
* Exploratory Data Analysis
* Automated profiling
* Preparing datasets for Machine Learning

## 👨‍💻 Author

**Om Giri**

---

⭐ If you find this project useful, feel free to explore the code and EDA report.
