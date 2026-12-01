from pathlib import Path
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"

train = pd.read_csv(PROCESSED_DIR / "train_merged.csv", parse_dates=["Date"])
test = pd.read_csv(PROCESSED_DIR / "test_merged.csv", parse_dates=["Date"])

# ---------- 1. Date features ----------
def add_date_features(df):
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Week"] = df["Date"].dt.isocalendar().week.astype(int)
    df["Quarter"] = df["Date"].dt.quarter
    df["Day"] = df["Date"].dt.day
    return df

# ---------- 2. Holiday features ----------
HOLIDAYS = {
    "SuperBowl": ["2010-02-12", "2011-02-11", "2012-02-10", "2013-02-08"],
    "LaborDay": ["2010-09-10", "2011-09-09", "2012-09-07", "2013-09-06"],
    "Thanksgiving": ["2010-11-26", "2011-11-25", "2012-11-23", "2013-11-29"],
    "Christmas": ["2010-12-31", "2011-12-30", "2012-12-28", "2013-12-27"],
}

def add_holiday_features(df):
    for name, dates in HOLIDAYS.items():
        df[f"Is{name}"] = df["Date"].isin(pd.to_datetime(dates)).astype(int)

    # الأسبوع اللي قبل الكريسماس (أقوى أسابيع التسوق)
    df["IsPreChristmas"] = (
        (df["Month"] == 12) & (df["Day"] >= 17) & (df["Day"] <= 24)
    ).astype(int)

    # عدد الأيام لحد أقرب كريسماس جاي (بحد أقصى 60 يوم)
    xmas_this_year = pd.to_datetime(df["Year"].astype(str) + "-12-25")
    xmas_next = xmas_this_year.where(df["Date"] <= xmas_this_year,
                                     xmas_this_year + pd.DateOffset(years=1))
    df["DaysToChristmas"] = (xmas_next - df["Date"]).dt.days.clip(upper=60)
    return df

# ---------- 3. Missing values ----------
def handle_missing(df):
    md_cols = [f"MarkDown{i}" for i in range(1, 6)]
    df["HasMarkDown"] = df[md_cols].notna().any(axis=1).astype(int)
    df[md_cols] = df[md_cols].fillna(0)

    # الترتيب بـ Store ثم Date قبل الملء (التصليح اللي اتفقنا عليه)
    df = df.sort_values(["Store", "Date"])
    for col in ["CPI", "Unemployment"]:
        df[col] = df.groupby("Store")[col].transform(lambda s: s.ffill().bfill())
    return df

# ---------- 4. Encoding ----------
def encode_features(df):
    df["IsHoliday"] = df["IsHoliday"].astype(int)
    df["Type"] = df["Type"].map({"A": 0, "B": 1, "C": 2})
    return df

# ---------- 5. Lag feature (مبيعات نفس الأسبوع من السنة اللي فاتت) ----------
# lag = 52 أسبوع = 364 يوم. كلها من الماضي، فمفيش Leakage.
lag_table = train[["Store", "Dept", "Date", "Weekly_Sales"]].copy()
lag_table["Date"] = lag_table["Date"] + pd.Timedelta(days=364)
lag_table = lag_table.rename(columns={"Weekly_Sales": "Lag_52"})

def add_lag_features(df):
    df = df.merge(lag_table, on=["Store", "Dept", "Date"],
                  how="left", validate="many_to_one")
    df["HasLag52"] = df["Lag_52"].notna().astype(int)
    return df

# ---------- Run ----------
outputs = {}
for name, df in [("train", train), ("test", test)]:
    df = add_date_features(df)
    df = add_holiday_features(df)
    df = handle_missing(df)
    df = encode_features(df)
    df = add_lag_features(df)
    df = df.sort_values(["Store", "Dept", "Date"]).reset_index(drop=True)
    outputs[name] = df

    df.to_csv(PROCESSED_DIR / f"{name}_features.csv", index=False)
    print(f"\n{name.upper()} shape:", df.shape)
    miss = df.isnull().sum()
    print("Missing values:\n", miss[miss > 0])
    print("Rows with Lag_52 available: %.1f%%" % (df["HasLag52"].mean() * 100))

# ---------- Check: Store-Dept في Test مش موجودة في Train ----------
train_pairs = set(zip(train["Store"], train["Dept"]))
test_pairs = set(zip(test["Store"], test["Dept"]))
unseen = test_pairs - train_pairs
print("\nStore-Dept pairs in test but not in train:", len(unseen))
print("Rows affected:", int(sum(p in unseen for p in zip(test["Store"], test["Dept"]))))

print("\nFEATURE ENGINEERING COMPLETED!")