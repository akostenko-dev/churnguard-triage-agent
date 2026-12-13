import json
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from src.ml.dataset import prepare_dataloaders
from src.ml.model import ChurnMLP


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# Compute loss and probabilities on validation or test split without gradient tracking
@torch.no_grad()
def evaluate_mlp(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    all_probs: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        logits = model(X_batch)
        loss = criterion(logits, y_batch)

        total_loss += loss.item() * len(y_batch)
        probs = torch.sigmoid(logits).cpu().numpy()

        all_probs.append(probs)
        all_targets.append(y_batch.cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    return avg_loss, np.concatenate(all_probs), np.concatenate(all_targets)


def compute_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5
) -> dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "f1": round(float(f1_score(y_true, y_pred)), 4),
    }


def main() -> None:
    cfg = load_config()
    seed = cfg["ml"]["random_seed"]
    set_seed(seed)

    processed_dir = Path(cfg["paths"]["processed_dir"])
    artifacts_dir = Path(cfg["paths"]["artifacts_dir"])
    device = torch.device("cpu")

    train_loader, val_loader, test_loader, input_dim, pos_weight = prepare_dataloaders(
        processed_dir=processed_dir,
        artifacts_dir=artifacts_dir,
        batch_size=cfg["ml"]["batch_size"],
    )

    # 1. Baseline: classic logistic regression for fair comparison
    X_train_np = train_loader.dataset.X.numpy()
    y_train_np = train_loader.dataset.y.numpy()
    X_test_np = test_loader.dataset.X.numpy()
    y_test_np = test_loader.dataset.y.numpy()

    baseline = LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=seed
    )
    baseline.fit(X_train_np, y_train_np)
    baseline_probs = baseline.predict_proba(X_test_np)[:, 1]
    baseline_metrics = compute_metrics(y_test_np, baseline_probs)

    # 2. PyTorch neural network (ChurnMLP)
    model = ChurnMLP(
        input_dim=input_dim,
        hidden_dims=cfg["ml"]["hidden_dims"],
        dropout=cfg["ml"]["dropout"],
    ).to(device)

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight], device=device)
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["ml"]["learning_rate"],
        weight_decay=cfg["ml"]["weight_decay"],
    )

    best_val_auc = -1.0
    best_model_path = artifacts_dir / "churn_mlp.pt"
    epochs = cfg["ml"]["epochs"]

    print(
        f"Starting ChurnMLP training (input_dim={input_dim}, pos_weight={pos_weight:.2f})..."
    )
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0

        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)

            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()

            train_loss_sum += loss.item() * len(y_batch)

        train_loss = train_loss_sum / len(train_loader.dataset)
        val_loss, val_probs, val_targets = evaluate_mlp(
            model, val_loader, criterion, device
        )
        val_metrics = compute_metrics(val_targets, val_probs)

        if val_metrics["roc_auc"] > best_val_auc:
            best_val_auc = val_metrics["roc_auc"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "input_dim": input_dim,
                    "hidden_dims": cfg["ml"]["hidden_dims"],
                    "dropout": cfg["ml"]["dropout"],
                },
                best_model_path,
            )

        if epoch % 5 == 0 or epoch == 1:
            print(
                f"Epoch {epoch:02d}/{epochs:02d} | "
                f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
                f"val_roc_auc={val_metrics['roc_auc']:.4f}"
            )

    # 3. Final evaluation of best checkpoint on held-out test.parquet
    checkpoint = torch.load(best_model_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    _, test_probs, test_targets = evaluate_mlp(model, test_loader, criterion, device)
    mlp_metrics = compute_metrics(test_targets, test_probs)

    report = {
        "baseline_logistic_regression_test": baseline_metrics,
        "pytorch_mlp_test": mlp_metrics,
        "best_val_roc_auc": best_val_auc,
    }
    with open(artifacts_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n--- Final Comparison on TEST ---")
    print(f"LogisticRegression : {baseline_metrics}")
    print(f"PyTorch ChurnMLP   : {mlp_metrics}")
    print(f"Artifacts saved to {artifacts_dir}/")


if __name__ == "__main__":
    main()