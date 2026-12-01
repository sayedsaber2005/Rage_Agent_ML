from pathlib import Path
import pandas as pd

# تحديد مكان المشروع
BASE_DIR = Path(__file__).resolve().parent

# مكان ملفات البيانات الأصلية
DATA_DIR = BASE_DIR / "data" / "raw"

# الملفات التي نريد فحصها
files = {
    "train": "train.csv",
    "features": "features.csv",
    "stores": "stores.csv",
    "test": "test.csv"
}


def inspect_file(file_name, file_path):
    print("\n" + "=" * 60)
    print(f"FILE: {file_name}")
    print("=" * 60)

    # التأكد من وجود الملف
    if not file_path.exists():
        print(f"ERROR: File not found: {file_path}")
        return

    # قراءة ملف CSV
    df = pd.read_csv(file_path)

    # 1. حجم البيانات
    print("\n1. Dataset Shape:")
    print(f"Rows: {df.shape[0]}")
    print(f"Columns: {df.shape[1]}")

    # 2. أسماء الأعمدة
    print("\n2. Column Names:")
    print(df.columns.tolist())

    # 3. أول خمس صفوف
    print("\n3. First 5 Rows:")
    print(df.head().to_string(index=False))

    # 4. أنواع البيانات
    print("\n4. Data Types:")
    print(df.dtypes)

    # 5. القيم الناقصة
    print("\n5. Missing Values:")
    missing = df.isnull().sum()
    print(missing[missing > 0] if missing.sum() > 0 else "No missing values")

    # 6. الصفوف المكررة
    print("\n6. Duplicate Rows:")
    print(df.duplicated().sum())

    # 7. الإحصائيات للأعمدة الرقمية
    print("\n7. Numerical Statistics:")
    print(df.describe().to_string())

    # فحص خاص بعمود المبيعات
    if "Weekly_Sales" in df.columns:
        print("\n8. Weekly Sales Analysis:")
        print(df["Weekly_Sales"].describe())
        print("Zero Sales:", (df["Weekly_Sales"] == 0).sum())
        print("Negative Sales:", (df["Weekly_Sales"] < 0).sum())


# فحص الملفات الأربعة
for name, file_name in files.items():
    file_path = DATA_DIR / file_name
    inspect_file(name, file_path)

print("\n" + "=" * 60)
print("DATA UNDERSTANDING COMPLETED!")
print("=" * 60)