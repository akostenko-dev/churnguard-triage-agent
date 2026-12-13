from pathlib import Path
import joblib
import pandas as pd
import torch
import yaml
from src.ml.model import ChurnMLP
from src.schemas.models import ChurnScoreResult, CustomerProfile


# Inference wrapper over the trained PyTorch ChurnMLP model and preprocessor
class ChurnPredictor:
    def __init__(self, config_path: str = "configs/config.yaml") -> None:
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        artifacts_dir = Path(cfg["paths"]["artifacts_dir"])
        self.high_risk_threshold: float = cfg["ml"]["churn_threshold"]
        self.device = torch.device("cpu")

        # 1. Load saved sklearn preprocessor
        self.preprocessor = joblib.load(artifacts_dir / "preprocessor.joblib")

        # 2. Restore ChurnMLP architecture and weights from checkpoint
        checkpoint = torch.load(
            artifacts_dir / "churn_mlp.pt",
            map_location=self.device,
            weights_only=True,
        )
        self.model = ChurnMLP(
            input_dim=checkpoint["input_dim"],
            hidden_dims=checkpoint["hidden_dims"],
            dropout=checkpoint["dropout"],
        ).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

    # Compute churn probability and determine customer risk level
    @torch.no_grad()
    def predict(self, customer: CustomerProfile) -> ChurnScoreResult:
        df = pd.DataFrame([customer.to_model_dict()])
        features = self.preprocessor.transform(df)
        if hasattr(features, "toarray"):
            features = features.toarray()

        tensor_x = torch.tensor(features, dtype=torch.float32, device=self.device)
        logit = self.model(tensor_x)
        prob = float(torch.sigmoid(logit).item())

        if prob >= self.high_risk_threshold:
            risk_level = "high"
        elif prob >= 0.40:
            risk_level = "medium"
        else:
            risk_level = "low"

        return ChurnScoreResult(
            churn_prob=round(prob, 4),
            risk_level=risk_level,
            model_used="ChurnMLP (PyTorch)",
        )


if __name__ == "__main__":
    predictor = ChurnPredictor()

    loyal_customer = CustomerProfile(
        customer_id="CUST-001",
        tenure_months=48,
        monthly_charges=45.0,
        total_charges=2160.0,
        contract_type="Two year",
        internet_service="DSL",
        payment_method="Credit card (automatic)",
    )
    risky_customer = CustomerProfile(
        customer_id="CUST-999",
        tenure_months=2,
        monthly_charges=95.0,
        total_charges=190.0,
        contract_type="Month-to-month",
        internet_service="Fiber optic",
        payment_method="Electronic check",
    )

    print("Loyal :", predictor.predict(loyal_customer))
    print("Risky :", predictor.predict(risky_customer))