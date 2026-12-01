
from pathlib import Path
import pandas as pd

# 1. تحديد مسار المشروع
BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"

# 2. قراءة البيانات بعد الدمج
train = pd.read_csv(PROCESSED_DIR / "train_merged.csv")
test = pd.read_csv(PROCESSED_DIR / "test_merged.csv")

# تحويل التاريخ
train["Date"] = pd.to_datetime(train["Date"])
test["Date"] = pd.to_datetime(test["Date"])

print("=" * 60)
print("EXPLORATORY DATA ANALYSIS - EDA")
print("=" * 60)

# 3. حجم البيانات
print("\n1. DATASET SHAPE")
print("Train:", train.shape)
print("Test:", test.shape)

# 4. أنواع الأعمدة
print("\n2. DATA TYPES")
print(train.dtypes)

# 5. الإحصائيات الأساسية
print("\n3. DESCRIPTIVE STATISTICS")
print(train.describe())

# 6. معلومات المبيعات
print("\n4. SALES INFORMATION")

print("Total Sales:", train["Weekly_Sales"].sum())
print("Average Sales:", train["Weekly_Sales"].mean())
print("Maximum Sales:", train["Weekly_Sales"].max())
print("Minimum Sales:", train["Weekly_Sales"].min())
print("Sales Standard Deviation:", train["Weekly_Sales"].std())

# 7. عدد المتاجر والأقسام
print("\n5. STORES AND DEPARTMENTS")

print("Number of Stores:", train["Store"].nunique())
print("Number of Departments:", train["Dept"].nunique())

print("\nEDA BASIC ANALYSIS COMPLETED!")


import matplotlib.pyplot as plt

# 8. Sales Over Time

# Group sales by date
sales_over_time = train.groupby("Date")["Weekly_Sales"].sum()

# Create chart
plt.figure(figsize=(14, 6))

plt.plot(
    sales_over_time.index,
    sales_over_time.values,
    linewidth=2
)

plt.title("Total Weekly Sales Over Time", fontsize=16)
plt.xlabel("Date")
plt.ylabel("Total Weekly Sales")

plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)

plt.tight_layout()

# Save chart
OUTPUT_DIR = BASE_DIR / "outputs" / "eda"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

plt.savefig(
    OUTPUT_DIR / "sales_over_time.png",
    dpi=300
)

plt.show()

print("\nSales Over Time Chart Created Successfully!")

# 9. Sales by Store

# Calculate total sales for each store
sales_by_store = (
    train.groupby("Store")["Weekly_Sales"]
    .sum()
    .sort_values(ascending=True)
)

# Create chart
plt.figure(figsize=(12, 8))

plt.barh(
    sales_by_store.index.astype(str),
    sales_by_store.values
)

plt.title("Total Sales by Store", fontsize=16)
plt.xlabel("Total Weekly Sales")
plt.ylabel("Store ID")

plt.grid(axis="x", alpha=0.3)
plt.tight_layout()

# Save chart
plt.savefig(
    OUTPUT_DIR / "sales_by_store.png",
    dpi=300
)

plt.show()

# Print top and bottom stores
print("\nTOP 5 STORES:")
print(sales_by_store.sort_values(ascending=False).head(5))

print("\nBOTTOM 5 STORES:")
print(sales_by_store.head(5))

print("\nSales by Store Chart Created Successfully!")

# 10. Sales by Department

sales_by_dept = (
    train.groupby("Dept")["Weekly_Sales"]
    .sum()
    .sort_values(ascending=False)
)

# Top 15 Departments
top_departments = sales_by_dept.head(15)

plt.figure(figsize=(12, 7))

plt.bar(
    top_departments.index.astype(str),
    top_departments.values
)

plt.title("Top 15 Departments by Total Sales")
plt.xlabel("Department ID")
plt.ylabel("Total Sales")

plt.xticks(rotation=45)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "sales_by_department.png",
    dpi=300
)

plt.show()

print("\nTOP 10 DEPARTMENTS:")
print(sales_by_dept.head(10))

print("\nBOTTOM 10 DEPARTMENTS:")
print(sales_by_dept.tail(10))

print("\nSales by Department Completed!")

# 11. Holiday vs Non-Holiday Sales

# Calculate total sales for each date
daily_sales = (
    train.groupby(["Date", "IsHoliday"])["Weekly_Sales"]
    .sum()
    .reset_index()
)

# Calculate average weekly sales
holiday_comparison = (
    daily_sales.groupby("IsHoliday")["Weekly_Sales"]
    .mean()
)

# Create chart
plt.figure(figsize=(9, 6))

labels = ["Non-Holiday", "Holiday"]
values = [
    holiday_comparison.get(False, 0),
    holiday_comparison.get(True, 0)
]

plt.bar(labels, values)

plt.title("Average Weekly Sales: Holiday vs Non-Holiday")
plt.xlabel("Week Type")
plt.ylabel("Average Total Weekly Sales")

plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

# Save chart
plt.savefig(
    OUTPUT_DIR / "holiday_comparison.png",
    dpi=300
)

plt.show()
plt.close()

# Print results
print("\nHOLIDAY SALES COMPARISON:")
print(holiday_comparison)

if holiday_comparison.get(False, 0) != 0:
    difference = (
        (holiday_comparison.get(True, 0) -
         holiday_comparison.get(False, 0))
        / holiday_comparison.get(False, 0)
    ) * 100

    print(f"\nHoliday Sales Difference: {difference:.2f}%")

print("\nHoliday Analysis Completed!")

# 12. Sales Distribution

plt.figure(figsize=(12, 6))

plt.hist(
    train["Weekly_Sales"],
    bins=100,
    edgecolor="black"
)

plt.title("Weekly Sales Distribution")
plt.xlabel("Weekly Sales")
plt.ylabel("Frequency")

plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "sales_distribution.png",
    dpi=300
)

plt.show()
plt.close()


# 13. Sales Outliers using Boxplot

plt.figure(figsize=(12, 5))

plt.boxplot(
    train["Weekly_Sales"].dropna(),
    orientation="horizontal"
)

plt.title("Weekly Sales - Outlier Detection")
plt.xlabel("Weekly Sales")

plt.grid(axis="x", alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "sales_outliers.png",
    dpi=300
)

plt.show()
plt.close()


# 14. Statistical Analysis

Q1 = train["Weekly_Sales"].quantile(0.25)
Q3 = train["Weekly_Sales"].quantile(0.75)

IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

outliers = train[
    (train["Weekly_Sales"] < lower_bound) |
    (train["Weekly_Sales"] > upper_bound)
]

print("\nOUTLIER ANALYSIS")
print("Q1:", Q1)
print("Q3:", Q3)
print("IQR:", IQR)
print("Lower Bound:", lower_bound)
print("Upper Bound:", upper_bound)
print("Number of Outliers:", len(outliers))
print("Outliers Percentage:",
      (len(outliers) / len(train)) * 100)

print("\nSales Distribution & Outlier Analysis Completed!")
# 15. Correlation Analysis

import seaborn as sns

# Select numerical columns
numerical_data = train.select_dtypes(include=["number"])

# Include IsHoliday in correlation
numerical_data["IsHoliday"] = train["IsHoliday"].astype(int)

# Correlation with Weekly Sales
sales_correlation = (
    numerical_data.corr()["Weekly_Sales"]
    .sort_values(ascending=False)
)

print("\nCORRELATION WITH WEEKLY SALES:")
print(sales_correlation)

# Correlation Matrix
correlation_matrix = numerical_data.corr()

plt.figure(figsize=(14, 10))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Correlation Matrix", fontsize=16)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "correlation_matrix.png",
    dpi=300
)

plt.show()
plt.close()

print("\nCorrelation Analysis Completed!")

