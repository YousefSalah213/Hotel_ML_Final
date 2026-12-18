from pathlib import Path

import joblib
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = PROJECT_DIR / "artifacts"
OUTPUT_DIR = PROJECT_DIR / "outputs"
DATA_PATH = PROJECT_DIR / "datasets" / "hotel_booking" / "H2_clean.pkl"

MODELS = {
    "Regression": {
        "LightGBM": "hotel_adr_lightgbm",
        "XGBoost": "hotel_adr_xgboost",
        "Random Forest": "hotel_adr_random_forest",
        "Extra Trees": "hotel_adr_extra_trees",
    },
    "Classification": {
        "Logistic Regression": "hotel_cancellation_logistic",
        "AdaBoost": "hotel_cancellation_adaboost",
        "CatBoost": "hotel_cancellation_catboost",
    },
    "Clustering": {
        "K-Means": "hotel_kmeans_experiment",
        "HDBSCAN (KNN assignment)": "hotel_clustering_hdbscan",
        "GMM": "hotel_gmm",
    },
}

BOOKING = {
    "LeadTime": 45,
    "ArrivalDateYear": 2026,
    "ArrivalDateMonth": "August",
    "ArrivalDateWeekNumber": 33,
    "ArrivalDateDayOfMonth": 15,
    "StaysInWeekendNights": 2,
    "StaysInWeekNights": 3,
    "Adults": 2,
    "Children": 0,
    "Babies": 0,
    "Meal": "BB",
    "Country": "PRT",
    "MarketSegment": "Online TA",
    "DistributionChannel": "TA/TO",
    "IsRepeatedGuest": 0,
    "PreviousCancellations": 0,
    "PreviousBookingsNotCanceled": 0,
    "ReservedRoomType": "A",
    "DepositType": "No Deposit",
    "Agent": "9",
    "Company": "NULL",
    "CustomerType": "Transient",
}


def choose(title, options):
    print(f"\n{title}")
    for index, option in enumerate(options, 1):
        print(f"  {index}. {option}")
    print("  0. Back / exit")
    while True:
        answer = input("Choice: ").strip()
        if answer == "0":
            return None
        if answer.isascii() and answer.isdecimal() and len(answer) <= len(str(len(options))):
            index = int(answer)
            if 1 <= index <= len(options):
                return options[index - 1]
        print("Enter one of the displayed numbers.")


def read_value(field, default):
    while True:
        value = input(f"{field} [{default}]: ").strip()
        if not value:
            return default
        if isinstance(default, str):
            return value
        try:
            number = type(default)(value)
        except ValueError:
            print("Enter a valid number.")
            continue
        if 0 <= number < float("inf"):
            return number
        print("Enter a finite, non-negative number.")


def show_dataset():
    hotel = pd.read_pickle(DATA_PATH)
    print(f"\nCleaned H2 dataset: {len(hotel):,} bookings, {len(hotel.columns)} columns")
    print(f"Cancellation rate: {hotel['IsCanceled'].mean():.2%}")
    print(f"Missing values: {int(hotel.isna().sum().sum()):,}")
    print(hotel[["LeadTime", "ADR", "Adults"]].describe().round(2).to_string())
    print("\nEDA figures:", OUTPUT_DIR / "eda")


def show_table(path, limit=None):
    print(f"\n{path.relative_to(PROJECT_DIR)}")
    if not path.is_file():
        print("No saved results for this report yet.")
        return
    table = pd.read_csv(path)
    shown = table if limit is None else table.head(limit)
    print(shown.round(4).to_string(index=False))
    if len(shown) < len(table):
        print(f"Showing {len(shown)} of {len(table)} rows. Full results are in the file above.")


def show_comparison():
    results = pd.read_csv(OUTPUT_DIR / "model_comparison.csv")
    for task in ("Regression", "Classification"):
        print(f"\n{task} — held-out test results")
        rows = results.loc[results["task"] == task].drop(columns="task").dropna(axis=1, how="all")
        print(rows.to_string(index=False))
    show_table(OUTPUT_DIR / "kmeans_experiment" / "baseline_vs_tuned.csv")
    print("\nResults are from completed runs. Models without a verified tuned run are omitted.")


def show_tuning():
    reports = {
        "LightGBM validation and test results": "lightgbm_results.csv",
        "Random Forest search": "random_forest_regression/tuning_results.csv",
        "CatBoost search": "catboost_classification/search_results.csv",
        "K-Means search": "kmeans_experiment/search_results.csv",
        "HDBSCAN search": "clustering/hdbscan_grid.csv",
    }
    name = choose("Tuning reports", list(reports))
    if name:
        show_table(OUTPUT_DIR / reports[name], limit=10)


def show_clusters():
    for report in ("cluster_sizes.csv", "numeric_profiles.csv", "categorical_profiles.csv"):
        show_table(OUTPUT_DIR / "kmeans_experiment" / report, limit=15)
    profile = OUTPUT_DIR / "clustering" / "hdbscan_cluster_profile.csv"
    if profile.is_file():
        show_table(profile)
    print("\nK-Means plot:", OUTPUT_DIR / "kmeans_experiment" / "clusters_pca.png")


def predict():
    task = choose("Prediction task", list(MODELS))
    if not task:
        return

    available = {}
    for name, stem in MODELS[task].items():
        versions = {
            version: ARTIFACT_DIR / f"{stem}_{version.lower()}.joblib"
            for version in ("Baseline", "Tuned")
        }
        saved = {version: path for version, path in versions.items() if path.is_file()}
        if saved:
            available[name] = saved

    if not available:
        print("No saved models are available for this task.")
        return
    name = choose("Available models", list(available))
    if not name:
        return
    version = choose("Available versions", list(available[name]))
    if not version:
        return
    mode = choose("Booking input", ["Use example booking", "Enter booking details"])
    if not mode:
        return

    model = joblib.load(available[name][version])
    booking = BOOKING.copy()
    if mode == "Enter booking details":
        for field, default in booking.items():
            booking[field] = read_value(field, default)

    if task == "Classification":
        booking["ADR"] = (
            100.0 if mode == "Use example booking" else read_value("Quoted ADR", 100.0)
        )
    if task == "Clustering":
        booking["TotalNights"] = booking["StaysInWeekendNights"] + booking["StaysInWeekNights"]
        booking["TotalGuests"] = booking["Adults"] + booking["Children"] + booking["Babies"]

    row = pd.DataFrame([booking])
    if hasattr(model, "feature_names_in_"):
        row = row[list(model.feature_names_in_)]
    value = model.predict(row)[0]
    print(f"\nSelected model: {name} ({version})")
    if task == "Regression":
        print(f"Predicted ADR: {value:.2f}")
    elif task == "Classification":
        probability = model.predict_proba(row)[0, list(model.classes_).index(1)]
        print(f"Quoted ADR: {booking['ADR']:.2f}")
        print(f"Cancellation prediction: {'Canceled' if int(value) == 1 else 'Not canceled'}")
        print(f"Estimated cancellation probability: {probability:.1%}")
    else:
        print("Cluster assignment: noise" if int(value) == -1 else f"Cluster assignment: {value}")

    if task != "Clustering":
        report = pd.read_csv(OUTPUT_DIR / "model_comparison.csv")
        match = report.loc[
            (report["task"] == task) & (report["model"] == name) & (report["version"] == version)
        ].drop(columns=["task", "model", "version"]).dropna(axis=1, how="all")
        if not match.empty:
            print("\nSaved test evaluation")
            print(match.to_string(index=False))
    elif name == "K-Means":
        print("Cluster evaluation:", OUTPUT_DIR / "kmeans_experiment" / "baseline_vs_tuned.csv")


def main():
    actions = {
        "Dataset analysis": show_dataset,
        "Model comparison": show_comparison,
        "Tuning results": show_tuning,
        "Predict a booking": predict,
        "Clustering analysis": show_clusters,
    }
    try:
        while action := choose("Hotel Booking ML", list(actions)):
            try:
                actions[action]()
            except (OSError, ValueError, KeyError, ImportError) as error:
                print(f"Unable to complete the action: {error}")
    except (EOFError, KeyboardInterrupt):
        print("\nExiting.")


if __name__ == "__main__":
    main()
