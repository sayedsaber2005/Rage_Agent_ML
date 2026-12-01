
from pathlib import Path
import pandas as pd

# تحديد مسارات المشروع
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "raw"

# قراءة الملفات
train = pd.read_csv(DATA_DIR / "train.csv")
features = pd.read_csv(DATA_DIR / "features.csv")
stores = pd.read_csv(DATA_DIR / "stores.csv")
test = pd.read_csv(DATA_DIR / "test.csv")

# تحويل التاريخ من نص إلى تاريخ فعلي
for df in [train, features, test]:
    df["Date"] = pd.to_datetime(df["Date"])

print("\n" + "=" * 60)
print("1. DATE RANGE ANALYSIS")
print("=" * 60)

for name, df in [
    ("TRAIN", train),
    ("FEATURES", features),
    ("TEST", test)
]:
    print(f"\n{name}")
    print("Start Date:", df["Date"].min())
    print("End Date:", df["Date"].max())
    print("Unique Dates:", df["Date"].nunique())

print("\n" + "=" * 60)
print("2. KEY DUPLICATES")
print("=" * 60)

print(
    "Train duplicate keys:",
    train.duplicated(["Store", "Dept", "Date"]).sum()
)

print(
    "Features duplicate keys:",
    features.duplicated(["Store", "Date"]).sum()
)

print(
    "Test duplicate keys:",
    test.duplicated(["Store", "Dept", "Date"]).sum()
)

print(
    "Stores duplicate IDs:",
    stores["Store"].duplicated().sum()
)

print("\n" + "=" * 60)
print("3. MISSING VALUES PERCENTAGE")
print("=" * 60)

missing = features.isnull().sum()
missing_percent = (missing / len(features)) * 100

missing_report = pd.DataFrame({
    "Missing_Count": missing,
    "Missing_Percentage": missing_percent.round(2)
})

print(missing_report[missing_report["Missing_Count"] > 0])

print("\n" + "=" * 60)
print("4. MARKDOWN MISSING VALUES BY YEAR")
print("=" * 60)

features["Year"] = features["Date"].dt.year

markdown_columns = [
    "MarkDown1", "MarkDown2", "MarkDown3",
    "MarkDown4", "MarkDown5"
]

print(
    features.groupby("Year")[markdown_columns]
    .apply(lambda group: group.isnull().mean().mul(100).round(2))
)

print("\n" + "=" * 60)
print("5. CHECK TRAIN AND FEATURES CONNECTION")
print("=" * 60)

train_features = train.merge(
    features[["Store", "Date"]].drop_duplicates(),
    on=["Store", "Date"],
    how="left",
    indicator=True
)

print(train_features["_merge"].value_counts())

print("\n" + "=" * 60)
print("6. CHECK TRAIN AND STORES CONNECTION")
print("=" * 60)

train_stores = train.merge(
    stores[["Store"]].drop_duplicates(),
    on="Store",
    how="left",
    indicator=True
)

print(train_stores["_merge"].value_counts())

print("\n" + "=" * 60)
print("7. STORE AND DEPARTMENT ANALYSIS")
print("=" * 60)

print("Unique Stores in Train:", train["Store"].nunique())
print("Unique Stores in Features:", features["Store"].nunique())
print("Unique Stores in Stores:", stores["Store"].nunique())

print("Unique Departments:", train["Dept"].nunique())

print(
    "Stores in Train but not in Stores:",
    sorted(set(train["Store"]) - set(stores["Store"]))
)

print("\n" + "=" * 60)
print("8. NEGATIVE SALES INVESTIGATION")
print("=" * 60)

negative_sales = train[train["Weekly_Sales"] < 0]

print("Negative Sales Count:", len(negative_sales))

print("\nNegative Sales by Store:")
print(negative_sales.groupby("Store").size().sort_values(ascending=False).head(10))

print("\nSample Negative Sales:")
print(negative_sales.head(10).to_string(index=False))

print("\n" + "=" * 60)
print("9. ZERO SALES INVESTIGATION")
print("=" * 60)

zero_sales = train[train["Weekly_Sales"] == 0]

print("Zero Sales Count:", len(zero_sales))
print(zero_sales.head(10).to_string(index=False))

print("\n" + "=" * 60)
print("DATA QUALITY INVESTIGATION COMPLETED!")
print("=" * 60)
