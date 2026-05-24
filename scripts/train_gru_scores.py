#!/usr/bin/env python3
"""Train a lightweight GRU score model and export a score matrix for backtests."""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import default_config
from data.dataset import init_data_loader


class GRUScoreModel(nn.Module):
    def __init__(self, num_features: int, hidden_size: int, num_layers: int, dropout: float):
        super().__init__()
        gru_dropout = dropout if num_layers > 1 else 0.0
        self.norm = nn.LayerNorm(num_features)
        self.gru = nn.GRU(
            input_size=num_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=gru_dropout,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x)
        out, _ = self.gru(x)
        return self.head(out[:, -1, :]).squeeze(-1)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_columns(df: pd.DataFrame, label_col: str, num_features: int | None) -> list[str]:
    labels = [c for c in df.columns if str(c).startswith("LABEL")]
    env_cols = [c for c in df.columns if str(c).startswith(("month_", "year_"))]
    feature_cols = [c for c in df.columns if c not in labels and c not in env_cols]
    if label_col not in df.columns:
        raise ValueError(f"label column not found: {label_col}")
    if num_features is not None:
        feature_cols = feature_cols[:num_features]
    return feature_cols


def train_one_epoch(model, loader, optimizer, device, max_steps: int) -> float:
    model.train()
    criterion = nn.MSELoss()
    losses = []
    for step, (batch_data, _) in enumerate(loader):
        if max_steps and step >= max_steps:
            break
        batch_data = batch_data.to(device).float()
        x = batch_data[:, :, :-1]
        y = batch_data[:, -1, -1]
        pred = model(x)
        loss = criterion(pred, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses)) if losses else float("nan")


@torch.no_grad()
def evaluate(model, loader, device, max_steps: int = 0) -> float:
    model.eval()
    criterion = nn.MSELoss()
    losses = []
    for step, (batch_data, _) in enumerate(loader):
        if max_steps and step >= max_steps:
            break
        batch_data = batch_data.to(device).float()
        x = batch_data[:, :, :-1]
        y = batch_data[:, -1, -1]
        pred = model(x)
        losses.append(float(criterion(pred, y).detach().cpu()))
    return float(np.mean(losses)) if losses else float("nan")


@torch.no_grad()
def predict_scores(model, loader, device) -> pd.DataFrame:
    model.eval()
    preds = []
    indices = []
    for batch_data, batch_indices in loader:
        batch_data = batch_data.to(device).float()
        x = batch_data[:, :, :-1]
        pred = model(x).detach().cpu().numpy()
        preds.append(pred)
        for item in batch_indices:
            if isinstance(item, list) and item:
                indices.append(item[-1])
            else:
                indices.append(item)

    pred_arr = np.concatenate(preds) if preds else np.array([], dtype=float)
    idx = pd.MultiIndex.from_tuples(indices, names=["datetime", "instrument"])
    long_df = pd.DataFrame({"score": pred_arr}, index=idx).reset_index()
    long_df["datetime"] = pd.to_datetime(long_df["datetime"])
    score_matrix = long_df.pivot_table(
        index="datetime",
        columns="instrument",
        values="score",
        aggfunc="first",
    ).sort_index()
    return score_matrix


def main() -> None:
    parser = argparse.ArgumentParser(description="Train GRU score model.")
    parser.add_argument("--data-path", default=str(ROOT / "data" / "csi_data_pro.pkl"))
    parser.add_argument("--output-name", default="GRU")
    parser.add_argument("--label-col", default="LABEL1")
    parser.add_argument("--num-features", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=20)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--max-steps-per-epoch", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--train-start", default=default_config.data.train_start)
    parser.add_argument("--train-end", default=default_config.data.train_end)
    parser.add_argument("--val-start", default=default_config.data.val_start)
    parser.add_argument("--val-end", default=default_config.data.val_end)
    parser.add_argument("--test-start", default=default_config.data.test_start)
    parser.add_argument("--test-end", default=default_config.data.test_end)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_pickle(args.data_path).sort_index()
    feature_cols = resolve_columns(df, args.label_col, args.num_features)
    selected_cols = feature_cols + [args.label_col]

    train_loader = init_data_loader(
        df,
        step_len=args.seq_len,
        shuffle=True,
        start=args.train_start,
        end=args.train_end,
        select_feature=selected_cols,
    )
    val_loader = init_data_loader(
        df,
        step_len=args.seq_len,
        shuffle=False,
        start=args.val_start,
        end=args.val_end,
        select_feature=selected_cols,
    )
    test_loader = init_data_loader(
        df,
        step_len=args.seq_len,
        shuffle=False,
        start=args.test_start,
        end=args.test_end,
        select_feature=selected_cols,
    )

    model = GRUScoreModel(
        num_features=len(feature_cols),
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    out_dir = ROOT / "output" / args.output_name
    ckpt_dir = out_dir / "checkpoints"
    scores_dir = out_dir / "scores"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    scores_dir.mkdir(parents=True, exist_ok=True)

    best_val = float("inf")
    history = []
    best_state = None
    for epoch in range(args.epochs):
        train_loss = train_one_epoch(model, train_loader, optimizer, device, args.max_steps_per_epoch)
        val_loss = evaluate(model, val_loader, device)
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss})
        print(f"epoch={epoch + 1} train_loss={train_loss:.6f} val_loss={val_loss:.6f}")
        if np.isfinite(val_loss) and val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save(
                {
                    "model_state_dict": best_state,
                    "num_features": len(feature_cols),
                    "feature_cols": feature_cols,
                    "args": vars(args),
                    "val_loss": best_val,
                },
                ckpt_dir / "gru_best_model.pt",
            )

    if best_state is not None:
        model.load_state_dict(best_state)

    pd.DataFrame(history).to_csv(out_dir / "training_metrics.csv", index=False)
    scores = predict_scores(model, test_loader, device)
    scores.to_pickle(scores_dir / "scores_from_model.pkl")
    scores.to_csv(scores_dir / "scores_from_model.csv")
    print(f"saved scores: {scores_dir / 'scores_from_model.pkl'} shape={scores.shape}")


if __name__ == "__main__":
    main()
