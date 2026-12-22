"""Archived within-dataset building-function experiment (optional PyTorch extra)."""

import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.data import Data
from torch_geometric.nn import RGCNConv

import random
import numpy as np
import pandas as pd
import geopandas as gpd

from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors

from .baselines import majority_predictions

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def compute_metrics(y_true, y_pred, label_mask=None):
    """
    y_true, y_pred: 1D numpy arrays of integer labels
    label_mask: boolean numpy array to select evaluation subset
    """
    if label_mask is not None:
        y_true = y_true[label_mask]
        y_pred = y_pred[label_mask]

    acc = accuracy_score(y_true, y_pred) * 100.0
    macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    weighted = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    return acc, macro, weighted


def normalize_minmax(arr):
    arr = np.asarray(arr, dtype=np.float32)
    mn = arr.min(axis=0)
    mx = arr.max(axis=0)
    denom = (mx - mn)
    denom[denom == 0] = 1.0
    return (arr - mn) / denom


def build_label_vector(morphology_gdf, label_col="category"):
    """
    Convert label column into integer labels.
    NaN / 'yes' / 'nan' are treated as unknown (-1).
    """
    raw = morphology_gdf[label_col].astype(str)
    is_unknown = morphology_gdf[label_col].isna() | (raw.str.lower() == "yes") | (raw.str.lower() == "nan")

    known_labels = morphology_gdf.loc[~is_unknown, label_col].astype(str).unique().tolist()
    known_labels = sorted(known_labels)

    label2id = {lab: i for i, lab in enumerate(known_labels)}
    y = np.full(len(morphology_gdf), fill_value=-1, dtype=np.int64)

    for i, v in enumerate(morphology_gdf[label_col].astype(str).tolist()):
        if is_unknown.iloc[i]:
            continue
        y[i] = label2id[str(v)]

    return y, label2id


def get_valid_labeled_indices(y_raw):
    """
    Keep only labeled classes with at least 2 samples for stratified split.
    Returns:
        valid_idx: indices used for evaluation
        rare_classes: class ids excluded
        counts: Series of class counts among labeled samples
    """
    labeled_idx = np.where(y_raw >= 0)[0]
    labeled_y = y_raw[labeled_idx]
    counts = pd.Series(labeled_y).value_counts().sort_index()

    valid_classes = counts[counts >= 2].index.tolist()
    rare_classes = counts[counts < 2].index.tolist()

    valid_mask = np.isin(y_raw, valid_classes)
    valid_idx = np.where(valid_mask)[0]

    return valid_idx, rare_classes, counts


class MLP(nn.Module):
    def __init__(self, in_dim, hidden=128, out_dim=10, dropout=0.5):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, out_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = self.drop(F.relu(self.fc1(x)))
        x = self.drop(F.relu(self.fc2(x)))
        return self.out(x)


def train_mlp(x, y_for_train, train_mask, val_mask, num_classes, lr=1e-3, weight_decay=1e-4, max_epochs=300, patience=30):
    model = MLP(in_dim=x.shape[1], hidden=128, out_dim=num_classes, dropout=0.5).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss()

    x_t = torch.tensor(x, dtype=torch.float32).to(DEVICE)
    y_t = torch.tensor(y_for_train, dtype=torch.long).to(DEVICE)

    train_mask_t = torch.tensor(train_mask, dtype=torch.bool).to(DEVICE)
    val_mask_t = torch.tensor(val_mask, dtype=torch.bool).to(DEVICE)

    best_val = float("inf")
    best_state = None
    bad = 0

    for epoch in range(max_epochs):
        model.train()
        opt.zero_grad()
        logits = model(x_t)
        loss = loss_fn(logits[train_mask_t], y_t[train_mask_t])
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            logits_val = model(x_t)
            val_loss = loss_fn(logits_val[val_mask_t], y_t[val_mask_t]).item()

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        pred = model(x_t).argmax(dim=1).detach().cpu().numpy()

    return pred


class RGCN(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_relations, dropout=0.5):
        super().__init__()
        self.conv1 = RGCNConv(in_channels, hidden_channels, num_relations)
        self.conv2 = RGCNConv(hidden_channels, hidden_channels, num_relations)
        self.conv3 = RGCNConv(hidden_channels, out_channels, num_relations)
        self.drop = nn.Dropout(dropout)

    def forward(self, data: Data):
        x, edge_index, edge_type = data.x, data.edge_index, data.edge_type
        x = self.drop(F.relu(self.conv1(x, edge_index, edge_type)))
        x = self.drop(F.relu(self.conv2(x, edge_index, edge_type)))
        x = self.conv3(x, edge_index, edge_type)
        return x


def train_rgcn(data, train_mask, val_mask, lr=1e-2, weight_decay=5e-4, max_epochs=500, patience=50):
    model = RGCN(
        in_channels=data.x.size(1),
        hidden_channels=64,
        out_channels=int(data.y.max().item()) + 1,
        num_relations=int(data.edge_type.max().item()) + 1,
        dropout=0.5
    ).to(DEVICE)

    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss()

    data = data.to(DEVICE)
    train_mask = train_mask.to(DEVICE)
    val_mask = val_mask.to(DEVICE)

    best_val = float("inf")
    best_state = None
    bad = 0

    for epoch in range(max_epochs):
        model.train()
        opt.zero_grad()
        out = model(data)
        loss = loss_fn(out[train_mask], data.y[train_mask])
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            out_val = model(data)
            val_loss = loss_fn(out_val[val_mask], data.y[val_mask]).item()

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        pred = model(data).argmax(dim=1).detach().cpu().numpy()

    return pred


def rule_based_predict(morphology_gdf, label_col="category"):
    """Reproduce the published baseline using all observed labels."""
    return majority_predictions(morphology_gdf["__y__"].values)


def run_evaluation(
    morphology_path,
    label_col="category",
    test_size=0.2,
    val_size=0.2,
    n_runs=5,
    out_csv=None
):
    print("Loading building morphology data...")

    # --- Load morphology data ---
    if not os.path.exists(morphology_path):
        raise FileNotFoundError(f"Morphology file not found: {morphology_path}")

    morphology_gdf = gpd.read_file(morphology_path)
    if morphology_gdf.crs is None:
        raise ValueError("Morphology GeoJSON has no CRS. Please set CRS before running.")
    morphology_gdf = morphology_gdf.to_crs(epsg=32648)

    # --- Labels ---
    if label_col not in morphology_gdf.columns:
        raise ValueError(f"Label column '{label_col}' not found in morphology data.")

    y_raw, label2id = build_label_vector(morphology_gdf, label_col=label_col)
    morphology_gdf["__y__"] = y_raw

    valid_labeled_idx, rare_classes, class_counts = get_valid_labeled_indices(y_raw)

    print(f"Original labeled buildings: {(y_raw >= 0).sum()}")
    print(f"Valid labeled buildings for split-based evaluation: {len(valid_labeled_idx)}")
    print(f"Number of classes with >=2 samples: {(class_counts >= 2).sum()}")

    if rare_classes:
        print(f"Excluded rare classes (<2 samples): {rare_classes}")

    if len(valid_labeled_idx) < 20:
        raise ValueError(f"Too few valid labeled buildings ({len(valid_labeled_idx)}) after excluding rare classes.")

    num_classes = len(label2id)
    print(f"Total number of known classes in data: {num_classes}")

    # --- Node features ---
    feat_cols = ["height_ag", "Foot_area", "Foot_Perim", "angle_from_north"]
    missing = set(feat_cols) - set(morphology_gdf.columns)
    if missing:
        raise ValueError(f'Missing morphology fields: {sorted(missing)}')

    morph_feats = morphology_gdf[feat_cols].fillna(0).values.astype(np.float32)

    # Placeholder POI proxy features
    poi_proxy = np.zeros((len(morph_feats), 3), dtype=np.float32)

    x = np.concatenate([normalize_minmax(morph_feats), normalize_minmax(poi_proxy)], axis=1)

    # --- Graph construction: KNN graph ---
    print("Building KNN graph...")
    centroids = morphology_gdf.geometry.centroid
    coords = np.stack([centroids.x.values, centroids.y.values], axis=1)

    k = 8
    nbrs = NearestNeighbors(n_neighbors=min(k + 1, len(coords)), algorithm="ball_tree")
    nbrs.fit(coords)
    _, inds = nbrs.kneighbors(coords)

    edges = []
    edge_types = []
    REL_BB = 0

    for i in range(len(coords)):
        for j in inds[i][1:]:
            edges.append((i, int(j)))
            edge_types.append(REL_BB)

    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    edge_type = torch.tensor(edge_types, dtype=torch.long)

    data = Data(
        x=torch.tensor(x, dtype=torch.float32),
        edge_index=edge_index,
        edge_type=edge_type
    )

    # --- Multi-run evaluation ---
    rows = []

    for run in range(n_runs):
        print(f"\n=== Run {run + 1}/{n_runs} ===")

        eval_y = y_raw[valid_labeled_idx]

        trainval_idx, test_idx = train_test_split(
            valid_labeled_idx,
            test_size=test_size,
            random_state=SEED + run,
            stratify=eval_y
        )

        trainval_y = y_raw[trainval_idx]

        train_idx, val_idx = train_test_split(
            trainval_idx,
            test_size=val_size,
            random_state=SEED + 100 + run,
            stratify=trainval_y
        )

        train_mask = torch.zeros(len(y_raw), dtype=torch.bool)
        val_mask = torch.zeros(len(y_raw), dtype=torch.bool)
        test_mask = torch.zeros(len(y_raw), dtype=torch.bool)

        train_mask[train_idx] = True
        val_mask[val_idx] = True
        test_mask[test_idx] = True

        y_for_torch = np.where(y_raw >= 0, y_raw, 0).astype(np.int64)
        data.y = torch.tensor(y_for_torch, dtype=torch.long)

        # ---- Rule-based baseline ----
        pred_rule = rule_based_predict(morphology_gdf, label_col=label_col)
        rule_acc, rule_macro, rule_weighted = compute_metrics(
            y_raw, pred_rule, label_mask=test_mask.numpy()
        )

        # Additional comparison only: no validation or test labels in the vote.
        train_majority = majority_predictions(y_raw, train_idx)
        train_acc, train_macro, train_weighted = compute_metrics(
            y_raw, train_majority, label_mask=test_mask.numpy()
        )

        # ---- MLP baseline ----
        pred_mlp = train_mlp(
            x=x,
            y_for_train=y_for_torch,
            train_mask=train_mask.numpy(),
            val_mask=val_mask.numpy(),
            num_classes=num_classes,
            lr=1e-3,
            weight_decay=1e-4,
            max_epochs=300,
            patience=30
        )
        mlp_acc, mlp_macro, mlp_weighted = compute_metrics(
            y_raw, pred_mlp, label_mask=test_mask.numpy()
        )

        # ---- RGCN ----
        pred_rgcn = train_rgcn(
            data=data,
            train_mask=train_mask,
            val_mask=val_mask,
            lr=1e-2,
            weight_decay=5e-4,
            max_epochs=500,
            patience=50
        )
        rgcn_acc, rgcn_macro, rgcn_weighted = compute_metrics(
            y_raw, pred_rgcn, label_mask=test_mask.numpy()
        )

        rows.append({
            "run": run + 1,
            "rule_acc": rule_acc,
            "rule_macro_f1": rule_macro,
            "rule_weighted_f1": rule_weighted,
            "train_majority_acc": train_acc,
            "train_majority_macro_f1": train_macro,
            "train_majority_weighted_f1": train_weighted,
            "mlp_acc": mlp_acc,
            "mlp_macro_f1": mlp_macro,
            "mlp_weighted_f1": mlp_weighted,
            "rgcn_acc": rgcn_acc,
            "rgcn_macro_f1": rgcn_macro,
            "rgcn_weighted_f1": rgcn_weighted,
            "n_original_labeled": int((y_raw >= 0).sum()),
            "n_valid_labeled": int(len(valid_labeled_idx)),
            "n_train": int(train_mask.sum().item()),
            "n_val": int(val_mask.sum().item()),
            "n_test": int(test_mask.sum().item()),
            "num_classes_total": int(num_classes),
            "num_classes_eval": int((class_counts >= 2).sum())
        })

        print(
            f"Rule Acc={rule_acc:.2f}, "
            f"MLP Acc={mlp_acc:.2f}, "
            f"RGCN Acc={rgcn_acc:.2f}"
        )

    df = pd.DataFrame(rows)

    # --- Summary ---
    summary = {}
    metric_keys = [
        "rule_acc", "rule_macro_f1", "rule_weighted_f1",
        "train_majority_acc", "train_majority_macro_f1", "train_majority_weighted_f1",
        "mlp_acc", "mlp_macro_f1", "mlp_weighted_f1",
        "rgcn_acc", "rgcn_macro_f1", "rgcn_weighted_f1"
    ]

    print("\n=== Summary (mean ± std) ===")
    for key in metric_keys:
        summary[key + "_mean"] = df[key].mean()
        summary[key + "_std"] = df[key].std()
        print(f"{key}: {summary[key + '_mean']:.4f} ± {summary[key + '_std']:.4f}")

    if out_csv:
        Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_csv, index=False, encoding="utf-8-sig")
        print(f"\nSaved per-run results to: {out_csv}")

    return df, summary


# =========================================================
