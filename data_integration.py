
from pathlib import Path
import pandas as pd

# 1. تحديد مسارات المشروع
BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

# إنشاء مجلد processed
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# 2. قراءة الملفات
print("Loading datasets...")

train = pd.read_csv(RAW_DIR / "train.csv")
test = pd.read_csv(RAW_DIR / "test.csv")
features = pd.read_csv(RAW_DIR / "features.csv")
stores = pd.read_csv(RAW_DIR / "stores.csv")

# 3. تحويل التاريخ
for df in [train, test, features]:
    df["Date"] = pd.to_datetime(df["Date"])

# 4. تجهيز Features للدمج
features_to_merge = features.drop(columns=["IsHoliday"])

# 5. دمج Train مع Features
train_merged = train.merge(
    features_to_merge,
    on=["Store", "Date"],
    how="left",
    validate="many_to_one",
    indicator="features_match"
)

print("\nTRAIN - Features Matching:")
print(train_merged["features_match"].value_counts())

train_merged.drop(columns=["features_match"], inplace=True)

# 6. دمج Train مع Stores
train_merged = train_merged.merge(
    stores,
    on="Store",
    how="left",
    validate="many_to_one"
)

# 7. دمج Test مع Features
test_merged = test.merge(
    features_to_merge,
    on=["Store", "Date"],
    how="left",
    validate="many_to_one",
    indicator="features_match"
)

print("\nTEST - Features Matching:")
print(test_merged["features_match"].value_counts())

test_merged.drop(columns=["features_match"], inplace=True)

# 8. دمج Test مع Stores
test_merged = test_merged.merge(
    stores,
    on="Store",
    how="left",
    validate="many_to_one"
)

# 9. حفظ الملفات
train_path = PROCESSED_DIR / "train_merged.csv"
test_path = PROCESSED_DIR / "test_merged.csv"

train_merged.to_csv(train_path, index=False)
test_merged.to_csv(test_path, index=False)

# 10. عرض النتائج
print("\n" + "=" * 50)
print("DATA INTEGRATION RESULTS")
print("=" * 50)

print("\nTrain Merged Shape:", train_merged.shape)
print("Test Merged Shape:", test_merged.shape)

print("\nTrain Columns:")
print(train_merged.columns.tolist())

print("\nTest Columns:")
print(test_merged.columns.tolist())

print("\nTrain Missing Values:")
print(train_merged.isnull().sum()[
    train_merged.isnull().sum() > 0
])

print("\nTest Missing Values:")
print(test_merged.isnull().sum()[
    test_merged.isnull().sum() > 0
])

print("\nSaved Files:")
print(train_path)
print(test_path)

print("\nDATA INTEGRATION COMPLETED!")
