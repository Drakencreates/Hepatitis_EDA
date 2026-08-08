# ============================================================
# 1. IMPORT REQUIRED LIBRARIES
# ============================================================

import kagglehub
import numpy as np
import os
import glob
import pandas as pd


# ============================================================
# 2. DOWNLOAD DATASET
# ============================================================

# Download the latest version of the Hepatitis dataset
path = kagglehub.dataset_download(
    "mragpavank/hepatitis-dataset"
)

print("Downloaded to:", path)

# Display files present in the downloaded dataset
print("Files in dataset folder:", os.listdir(path))


# ============================================================
# 3. LOAD DATASET
# ============================================================

# Find CSV files in the downloaded folder
csv_files = glob.glob(os.path.join(path, "*.csv"))

# Load the first CSV file into a DataFrame
df = pd.read_csv(csv_files[0])


# ============================================================
# 4. INITIAL DATA EXPLORATION
# ============================================================

# Display number of rows and columns
print("\nNumber of rows:", df.shape[0])
print("Number of columns:", df.shape[1])

# Display basic information about the dataset
print("\n--- Dataset Information ---")
df.info()

# Display statistical summary
print("\n--- Statistical Summary ---")
print(df.describe())


# ============================================================
# 5. HANDLE MISSING VALUES
# ============================================================

from ydata_profiling import ProfileReport

profile = ProfileReport(df, title="Hepatitis Dataset EDA")

profile.to_file("hepatitis_report.html")

# Replace '?' with NaN
df = df.replace('?', np.nan)


# ============================================================
# 6. DEFINE COLUMN TYPES
# ============================================================

# Numerical columns
numeric_col = [
    'ID',
    'age',
    'bili',
    'alk',
    'sgot',
    'albu',
    'protime'
]

# Categorical/String columns
miss_strcol = [
    "steroid",
    "fatigue",
    "malaise",
    "anorexia",
    "liverBig",
    "liverFirm",
    "spleen",
    "spiders",
    "ascites",
    "varices"
]


# ============================================================
# 7. CONVERT NUMERICAL COLUMNS
# ============================================================

# Convert numerical columns from string/object to numeric type
# Invalid values are converted to NaN
for col in numeric_col:
    df[col] = pd.to_numeric(
        df[col],
        errors='coerce'
    )

print("\n--- Updated Data Information ---")
df.info()


# ============================================================
# 8. CHECK MISSING VALUES
# ============================================================

print("\n--- Missing Values Before Imputation ---")
print(df.isnull().sum())


# ============================================================
# 9. HANDLE MISSING VALUES IN CATEGORICAL COLUMNS
# ============================================================

# Replace missing categorical values with the mode
for col in miss_strcol:
    df[col] = df[col].fillna(
        df[col].mode()[0]
    )


# ============================================================
# 10. HANDLE MISSING VALUES IN NUMERICAL COLUMNS
# ============================================================

# Replace missing numerical values with the median
for col in numeric_col:
    df[col] = df[col].fillna(
        df[col].median()
    )


# ============================================================
# 11. CHECK FOR DUPLICATE ROWS
# ============================================================

print("\n--- Duplicate Rows ---")
print("Number of duplicated rows:", df.duplicated().sum())


# ============================================================
# 12. REMOVE DUPLICATE ROWS
# ============================================================

df = df.drop_duplicates(
    keep='first'
)


# ============================================================
# 13. CHECK DATA AFTER CLEANING
# ============================================================

print("\n--- Data After Cleaning ---")

df.info()

print("\nMissing values:")
print(df.isnull().sum())


# ============================================================
# 14. NUMERICAL DATA SUMMARY BEFORE OUTLIER TREATMENT
# ============================================================

print("\n--- Numerical Summary Before Outlier Treatment ---")
print(df[numeric_col].describe())


# ============================================================
# 15. DETECT AND TREAT OUTLIERS USING IQR
# ============================================================

for col in numeric_col:

    # Calculate first quartile
    q1 = df[col].quantile(0.25)

    # Calculate third quartile
    q3 = df[col].quantile(0.75)

    # Calculate Interquartile Range
    IQR = q3 - q1

    # Calculate lower and upper limits
    lower_limit = q1 - 1.5 * IQR
    upper_limit = q3 + 1.5 * IQR

    # Identify outliers
    outliers = df[
        (df[col] < lower_limit) |
        (df[col] > upper_limit)
    ]

    print(
        f"{col}: {len(outliers)} outliers"
    )

    # Cap outliers instead of deleting rows
    df[col] = df[col].clip(
        lower=lower_limit,
        upper=upper_limit
    )


# ============================================================
# 16. NUMERICAL SUMMARY AFTER OUTLIER TREATMENT
# ============================================================

print("\n--- Numerical Summary After Outlier Treatment ---")
print(df[numeric_col].describe())


# ============================================================
# 17. VERIFY OUTLIERS AFTER TREATMENT
# ============================================================

print("\n--- Outlier Verification ---")

for col in numeric_col:

    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)

    IQR = q3 - q1

    lower_limit = q1 - 1.5 * IQR
    upper_limit = q3 + 1.5 * IQR

    outliers = df[
        (df[col] < lower_limit) |
        (df[col] > upper_limit)
    ]

    print(
        f"{col}: {len(outliers)} outliers"
    )


# ============================================================
# 18. FINAL DATASET VALIDATION
# ============================================================

print("\n============================================================")
print("FINAL DATASET VALIDATION")
print("============================================================")

# Dataset shape
print("\nShape:", df.shape)

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Duplicate rows
print("\nDuplicates:", df.duplicated().sum())

# Data types
print("\nData Types:")
df.info()

# Final numerical summary
print("\nFinal Numerical Summary:")
print(df[numeric_col].describe())


# ============================================================
# 19. CATEGORICAL VALUE ANALYSIS
# ============================================================

string_cols = [
    "steroid",
    "fatigue",
    "malaise",
    "anorexia",
    "liverBig",
    "liverFirm",
    "spleen",
    "spiders",
    "ascites",
    "varices"
]


# Display frequency of each category
print("\n--- Categorical Value Counts ---")

for col in string_cols:

    print(f"\n{col}")
    print(df[col].value_counts())


# ============================================================
# 20. CHECK UNIQUE CATEGORIES
# ============================================================

print("\n--- Unique Values in Categorical Columns ---")

for col in string_cols:

    print(f"\n{col}:")
    print(df[col].unique())


# ============================================================
# 21. FINAL STATUS
# ============================================================

print("\n============================================================")
print("DATA CLEANING AND EDA COMPLETED")
print("============================================================")

print("Rows:", df.shape[0])
print("Columns:", df.shape[1])
print("Missing values:", df.isnull().sum().sum())
print("Duplicate rows:", df.duplicated().sum())

profile2 = ProfileReport(df, title="Hepatitis Dataset EDA")

profile2.to_file("hepatitis_report_after_EDA.html")




