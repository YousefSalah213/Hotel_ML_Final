import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# 1. Download and load the dataset
DOWNLOAD_URL = (
    "https://raw.githubusercontent.com/"
    "afaq-ahmad/Hotel-booking-demand-Case-Study/master/H2.csv"
)
PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_DIR / "datasets" / "hotel_booking"
CSV_PATH = DATA_DIR / "H2.csv"
DATA_DIR.mkdir(parents=True, exist_ok=True)

if not CSV_PATH.exists():
    print("Downloading hotel booking dataset...")
    urllib.request.urlretrieve(DOWNLOAD_URL, CSV_PATH)
    print("Download complete!")
else:
    print("Dataset already downloaded.")

hotel = pd.read_csv(CSV_PATH)
print("\nFirst five rows:\n", hotel.head(), sep="")
print("\nDataset dimensions:", hotel.shape)
print("\nColumn names:\n", hotel.columns.tolist(), sep="")


# 2. Data understanding and EDA
print("\nDATA UNDERSTANDING")
print("\nData types:\n", hotel.dtypes, sep="")
print("\nSummary statistics:\n", hotel.describe(include="all").T, sep="")

missing_summary = pd.DataFrame({
    "Missing_Count": hotel.isnull().sum(),
    "Missing_Percent": (hotel.isnull().mean() * 100).round(2),
})
missing_summary = missing_summary[missing_summary["Missing_Count"] > 0].sort_values(
    "Missing_Count", ascending=False
)
print("\nColumns containing missing values:")
print(missing_summary if not missing_summary.empty else "No missing values found.")

print("\nExact duplicate rows:", int(hotel.duplicated().sum()))

categorical_check_cols = hotel.select_dtypes(include=["object", "category"]).columns.tolist()
for col in ["Agent", "Company"]:  # IDs are categories, not continuous quantities.
    if col in hotel.columns and col not in categorical_check_cols:
        categorical_check_cols.append(col)
print("\nNumber of distinct values per categorical column:")
for col in categorical_check_cols:
    print(f"{col}: {hotel[col].nunique(dropna=True)} distinct values")

print("\nSuspicious-value checks:")
nonnegative_columns = [
    "LeadTime", "StaysInWeekendNights", "StaysInWeekNights", "Adults",
    "Children", "Babies", "ADR", "DaysInWaitingList",
]
for col in nonnegative_columns:
    if col in hotel.columns:
        print(f"{col} below zero: {int((hotel[col] < 0).fillna(False).sum())}")

for col, low, high in [
    ("ArrivalDateDayOfMonth", 1, 31),
    ("ArrivalDateWeekNumber", 1, 53),
]:
    if col in hotel.columns:
        invalid = hotel[col].notna() & ~hotel[col].between(low, high)
        print(f"{col} outside {low}-{high}: {int(invalid.sum())}")

# IQR only flags possible outliers; it does not remove or alter them.
print("\nPossible numerical outliers (IQR method):")
for col in [
    "LeadTime", "ADR", "StaysInWeekendNights", "StaysInWeekNights",
    "Adults", "Children", "Babies",
]:
    if col not in hotel.columns:
        continue
    values = hotel[col].dropna()
    if values.empty:
        continue
    q1, q3 = values.quantile([0.25, 0.75])
    iqr = q3 - q1
    outliers = (hotel[col] < q1 - 1.5 * iqr) | (hotel[col] > q3 + 1.5 * iqr)
    print(f"{col}: {int(outliers.sum())} possible outliers")


# 3. Exploratory plots
if "IsCanceled" in hotel.columns:
    hotel["IsCanceled"].value_counts().sort_index().plot(kind="bar")
    plt.title("Hotel Booking Cancellation Distribution")
    plt.xlabel("IsCanceled (0 = No, 1 = Yes)")
    plt.ylabel("Number of Bookings")
    plt.tight_layout()
    plt.show()

if not missing_summary.empty:
    missing_summary["Missing_Percent"].sort_values().plot(kind="barh")
    plt.title("Percentage of Missing Values by Column")
    plt.xlabel("Missing values (%)")
    plt.ylabel("Column")
    plt.tight_layout()
    plt.show()

for col in ["LeadTime", "ADR"]:
    if col in hotel.columns:
        values = hotel[col].dropna()
        if not values.empty:
            display_upper = values.quantile(0.99)
            plt.figure(figsize=(8, 4))
            plt.hist(values.clip(upper=display_upper), bins=40)
            plt.title(f"Distribution of {col} (display capped at P99)")
            plt.xlabel(col)
            plt.ylabel("Frequency")
            plt.tight_layout()
            plt.show()


# 4. Basic data cleaning
print("\nDATA CLEANING")
rows_before = len(hotel)
hotel = hotel.drop_duplicates().reset_index(drop=True)
print("Exact duplicate rows removed:", rows_before - len(hotel))
print("Rows remaining:", len(hotel))

TARGET_COLUMN = "IsCanceled"
if TARGET_COLUMN not in hotel.columns:
    raise ValueError(f"Target column '{TARGET_COLUMN}' was not found.")

# Convert invalid/missing target values to NaN, then remove those rows.
hotel[TARGET_COLUMN] = pd.to_numeric(hotel[TARGET_COLUMN], errors="coerce")
missing_target_count = int(hotel[TARGET_COLUMN].isna().sum())
if missing_target_count:
    print("Rows removed because the target is missing or invalid:", missing_target_count)
    hotel = hotel.dropna(subset=[TARGET_COLUMN]).reset_index(drop=True)

if not hotel[TARGET_COLUMN].isin([0, 1]).all():
    raise ValueError("IsCanceled must contain only 0 and 1.")
hotel[TARGET_COLUMN] = hotel[TARGET_COLUMN].astype(int)
print("\nTarget distribution:\n", hotel[TARGET_COLUMN].value_counts(), sep="")


# 5. Convert Agent and Company identifiers to categorical values
def id_to_category(value):
    if pd.isna(value):
        return np.nan
    try:
        number = float(value)
        if number.is_integer():
            return str(int(number))
    except (TypeError, ValueError):
        pass
    return str(value)

for col in ["Agent", "Company"]:
    if col in hotel.columns:
        hotel[col] = hotel[col].map(id_to_category)


# 6. Save the cleaned dataset for the Classification and Regression scripts
CLEAN_PATH = DATA_DIR / "H2_clean.pkl"
hotel.to_pickle(CLEAN_PATH)
print("\nCleaned dataset dimensions:", hotel.shape)
print("Saved cleaned dataset to:", CLEAN_PATH)
