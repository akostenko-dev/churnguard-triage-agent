from pathlib import Path
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split


FEATURE_COLUMNS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]


def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def clean_telco_dataframe(raw_csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(raw_csv_path)

    # Strip leading and trailing whitespace from string columns
    str_cols = df.select_dtypes(include="object").columns
    for col in str_cols:
        df[col] = df[col].astype(str).str.strip()

    # Customers with 0 tenure can have blank TotalCharges strings -> coerce to float and fill with 0.0
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="raise").astype(float)
    df["tenure"] = pd.to_numeric(df["tenure"], errors="raise").astype(int)
    df["SeniorCitizen"] = pd.to_numeric(df["SeniorCitizen"], errors="raise").astype(int)

    # Target variable: 1 = churned, 0 = retained
    df["churn"] = (df["Churn"] == "Yes").astype(int)

    keep_cols = ["customerID"] + FEATURE_COLUMNS + ["churn"]
    clean_df = df[keep_cols].copy()

    # Drop duplicate records by customerID if present
    clean_df = clean_df.drop_duplicates(subset=["customerID"]).reset_index(drop=True)
    return clean_df


def main() -> None:
    cfg = load_config()
    raw_dir = Path(cfg["paths"]["raw_dir"])
    processed_dir = Path(cfg["paths"]["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)

    csv_files = list(raw_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"CSV file not found in directory {raw_dir}")
    raw_csv_path = csv_files[0]
    print(f"Reading raw data from: {raw_csv_path}")

    df = clean_telco_dataframe(raw_csv_path)

    seed = cfg["ml"]["random_seed"]
    test_size = cfg["ml"]["test_size"]
    val_size = cfg["ml"]["val_size"]

    # Stratified split prior to any feature scaling
    train_df, temp_df = train_test_split(
        df,
        test_size=(test_size + val_size),
        random_state=seed,
        stratify=df["churn"],
    )
    relative_val_size = val_size / (test_size + val_size)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=(1.0 - relative_val_size),
        random_state=seed,
        stratify=temp_df["churn"],
    )

    train_df.to_parquet(processed_dir / "train.parquet", index=False)
    val_df.to_parquet(processed_dir / "val.parquet", index=False)
    test_df.to_parquet(processed_dir / "test.parquet", index=False)

    print(
        f"Done! Saved to {processed_dir}: "
        f"train={len(train_df)}, val={len(val_df)}, test={len(test_df)}"
    )
    print(f"Churn rate (train): {train_df['churn'].mean():.3f}")


if __name__ == "__main__":
    main()