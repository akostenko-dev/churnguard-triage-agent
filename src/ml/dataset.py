from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import DataLoader, Dataset


NUMERIC_FEATURES = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]

CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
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
]


# PyTorch Dataset for tabular churn features
class ChurnTabularDataset(Dataset):
    def __init__(self, features: np.ndarray, targets: np.ndarray) -> None:
        self.X = torch.tensor(features, dtype=torch.float32)
        self.y = torch.tensor(targets, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]


# Build preprocessing pipeline with numeric standardization and one-hot encoding
def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )


# Load parquet splits, fit preprocessor strictly on train, and build DataLoaders
def prepare_dataloaders(
    processed_dir: Path,
    artifacts_dir: Path,
    batch_size: int = 64,
) -> tuple[DataLoader, DataLoader, DataLoader, int, float]:
    train_df = pd.read_parquet(processed_dir / "train.parquet")
    val_df = pd.read_parquet(processed_dir / "val.parquet")
    test_df = pd.read_parquet(processed_dir / "test.parquet")

    preprocessor = build_preprocessor()

    # Fit strictly on train split to prevent data leakage
    X_train = preprocessor.fit_transform(train_df)
    X_val = preprocessor.transform(val_df)
    X_test = preprocessor.transform(test_df)

    # Save fitted preprocessor to disk for inference
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, artifacts_dir / "preprocessor.joblib")

    y_train = train_df["churn"].to_numpy(dtype=np.float32)
    y_val = val_df["churn"].to_numpy(dtype=np.float32)
    y_test = test_df["churn"].to_numpy(dtype=np.float32)

    # Compute positive class weight (negative-to-positive ratio) for class imbalance
    num_pos = float(y_train.sum())
    num_neg = float(len(y_train) - num_pos)
    pos_weight = num_neg / max(num_pos, 1.0)

    train_dataset = ChurnTabularDataset(X_train, y_train)
    val_dataset = ChurnTabularDataset(X_val, y_val)
    test_dataset = ChurnTabularDataset(X_test, y_test)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    input_dim = X_train.shape[1]
    return train_loader, val_loader, test_loader, input_dim, pos_weight