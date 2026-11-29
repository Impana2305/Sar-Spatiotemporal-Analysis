import argparse
import os
import csv
import json
import time
import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

from dataset import Sen1FloodsDataset, SameSceneTemporalSARDataset
from models import ConvAutoencoder, TemporalTransformerPredictor
from train import train_autoencoder, train_temporal_model
from utils import set_seed, load_config, calculate_metrics


def read_available_pairs(csv_path, s1_dir, label_dir):
    pairs = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) >= 2:
                s1_p = os.path.join(s1_dir, row[0].strip())
                lbl_p = os.path.join(label_dir, row[1].strip())
                if os.path.exists(s1_p) and os.path.exists(lbl_p):
                    pairs.append((s1_p, lbl_p))
    return pairs


def extract_pixel_features(pairs, autoencoder, device, target_size=(256, 256), grid_size=64):
    """Extract combined SAR backscatter + autoencoder latent features at grid_size x grid_size."""
    ds = Sen1FloodsDataset(pairs, target_size=target_size)
    loader = DataLoader(ds, batch_size=1, shuffle=False)
    feats_list, labels_list = [], []
    with torch.no_grad():
        for img, label in loader:
            img = img.to(device)
            _, latent = autoencoder(img)
            img_ds = F.interpolate(img, size=(grid_size, grid_size), mode="bilinear", align_corners=False)
            lat_ds = F.interpolate(latent, size=(grid_size, grid_size), mode="bilinear", align_corners=False)
            vv = img_ds[:, 0:1]
            vh = img_ds[:, 1:2]
            diff = vv - vh
            ratio = torch.clamp(vv / (vh + 1e-4), 0.0, 5.0)
            combined = torch.cat([vv, vh, diff, ratio, lat_ds], dim=1)  # [1, 260, G, G]
            f_np = combined.squeeze(0).cpu().numpy().reshape(combined.shape[1], -1).T
            lbl = F.interpolate(label.float().unsqueeze(0), size=(grid_size, grid_size), mode="nearest").squeeze().numpy().flatten()
            valid = lbl != -1
            feats_list.append(f_np[valid])
            labels_list.append(lbl[valid].astype(int))
    return np.concatenate(feats_list), np.concatenate(labels_list)


def balanced_sample(X, y, max_per_class=6000, seed=42):
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    n_pos = min(len(pos_idx), max_per_class)
    n_neg = min(len(neg_idx), max_per_class)
    sel_pos = rng.choice(pos_idx, n_pos, replace=False)
    sel_neg = rng.choice(neg_idx, n_neg, replace=False)
    idx = np.concatenate([sel_pos, sel_neg])
    rng.shuffle(idx)
    return X[idx], y[idx]


def compute_dict(y_true, y_pred, train_time):
    iou, acc, prec, rec, f1, dice = calculate_metrics(
        torch.tensor(y_pred, dtype=torch.long),
        torch.tensor(y_true, dtype=torch.long),
    )
    return {
        "iou": round(float(iou), 4),
        "dice": round(float(dice), 4),
        "accuracy": round(float(acc), 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1_score": round(float(f1), 4),
        "train_time_s": round(float(train_time), 2),
    }


class SimpleCNNClassifier(nn.Module):
    def __init__(self, in_dim=260):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        return self.net(x)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-ae", action="store_true", help="Reuse existing best_autoencoder.pth")
    args = parser.parse_args()

    config = load_config("config.json")
    set_seed(config["training"]["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    target_size = tuple(config["data"]["target_size"])

    s1_dir = config["data"]["s1_dir"]
    lbl_dir = config["data"]["label_dir"]
    all_train = read_available_pairs("data/sen1floods11/flood_train_data.csv", s1_dir, lbl_dir)
    test_pairs = read_available_pairs("data/sen1floods11/flood_test_data.csv", s1_dir, lbl_dir)

    split_at = int(0.82 * len(all_train))
    train_pairs = all_train[:split_at]
    val_pairs = all_train[split_at:]
    print(f"Dataset splits -> Train: {len(train_pairs)}, Val: {len(val_pairs)}, Test: {len(test_pairs)}", flush=True)

    os.makedirs("models", exist_ok=True)

    # 1. Train ConvAutoencoder
    autoencoder = ConvAutoencoder(dropout_rate=config["model"]["dropout_rate"]).to(device)
    if args.skip_ae and os.path.exists("models/best_autoencoder.pth"):
        print("Reusing existing models/best_autoencoder.pth", flush=True)
        ae_time = 0.0
    else:
        ae_train_ds = Sen1FloodsDataset(train_pairs, target_size=target_size)
        ae_val_ds = Sen1FloodsDataset(val_pairs, target_size=target_size)
        ae_train_loader = DataLoader(ae_train_ds, batch_size=8, shuffle=True, num_workers=0)
        ae_val_loader = DataLoader(ae_val_ds, batch_size=8, shuffle=False, num_workers=0)

        t0 = time.time()
        train_autoencoder(autoencoder, ae_train_loader, ae_val_loader, num_epochs=15, lr=1e-3, device=device)
        ae_time = time.time() - t0
    autoencoder.load_state_dict(torch.load("models/best_autoencoder.pth", map_location=device, weights_only=True))
    autoencoder.eval()

    # Compute Autoencoder test MSE
    ae_test_ds = Sen1FloodsDataset(test_pairs, target_size=target_size)
    ae_test_loader = DataLoader(ae_test_ds, batch_size=8, shuffle=False, num_workers=0)
    mse_loss = nn.MSELoss()
    total_mse = 0.0
    with torch.no_grad():
        for data, _ in ae_test_loader:
            data = data.to(device)
            recon, _ = autoencoder(data)
            total_mse += mse_loss(recon, data).item() * data.size(0)
    ae_test_mse = total_mse / len(ae_test_ds)
    print(f"Autoencoder Test MSE: {ae_test_mse:.5f}")

    # 2. Extract Pixel Features for ML & SimpleCNN Baselines
    print("Extracting pixel features for ML/CNN models...")
    X_tr_raw, y_tr_raw = extract_pixel_features(train_pairs, autoencoder, device, target_size=target_size, grid_size=64)
    X_te, y_te = extract_pixel_features(test_pairs, autoencoder, device, target_size=target_size, grid_size=64)
    X_tr, y_tr = balanced_sample(X_tr_raw, y_tr_raw, max_per_class=8000, seed=42)
    print(f"Balanced Train: {X_tr.shape} (pos={int(y_tr.sum())}), Real Test: {X_te.shape} (pos={int(y_te.sum())})")

    results = {
        "dataset": "Sen1Floods11 (Sentinel-1 Hand-Labeled SAR)",
        "train_chips": len(train_pairs),
        "val_chips": len(val_pairs),
        "test_chips": len(test_pairs),
        "autoencoder_test_mse": round(float(ae_test_mse), 5),
        "autoencoder_train_time_s": round(float(ae_time), 2),
        "models": {},
    }

    # Model A: Random Forest
    print("Training Random Forest...")
    t0 = time.time()
    rf = RandomForestClassifier(n_estimators=100, max_depth=15, class_weight="balanced", n_jobs=-1, random_state=42)
    rf.fit(X_tr, y_tr)
    rf_time = time.time() - t0
    rf_pred = rf.predict(X_te)
    joblib.dump(rf, "models/random_forest.pkl")
    results["models"]["Random Forest"] = compute_dict(y_te, rf_pred, rf_time)
    print("Random Forest:", results["models"]["Random Forest"])

    # Model B: Gradient Boosting (HistGradientBoosting)
    print("Training Gradient Boosting...", flush=True)
    t0 = time.time()
    gb = HistGradientBoostingClassifier(max_iter=120, max_depth=8, learning_rate=0.1, random_state=42)
    gb.fit(X_tr, y_tr)
    gb_time = time.time() - t0
    gb_probs = gb.predict_proba(X_te)[:, 1]
    gb_pred = (gb_probs > 0.6).astype(int)
    results["models"]["Gradient Boosting"] = compute_dict(y_te, gb_pred, gb_time)
    print("Gradient Boosting:", results["models"]["Gradient Boosting"], flush=True)

    # Model C: Simple CNN / MLP Classifier
    print("Training Simple CNN...")
    cnn = SimpleCNNClassifier(in_dim=X_tr.shape[1]).to(device)
    opt = torch.optim.Adam(cnn.parameters(), lr=1e-3, weight_decay=1e-4)
    ce = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 1.0], device=device))
    cnn_loader = DataLoader(TensorDataset(torch.tensor(X_tr, dtype=torch.float32), torch.tensor(y_tr, dtype=torch.long)), batch_size=256, shuffle=True)
    t0 = time.time()
    for _ in range(15):
        cnn.train()
        for xb, yb in cnn_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            ce(cnn(xb), yb).backward()
            opt.step()
    cnn_time = time.time() - t0
    cnn.eval()
    with torch.no_grad():
        cnn_probs = torch.softmax(cnn(torch.tensor(X_te, dtype=torch.float32, device=device)), dim=1)[:, 1].cpu().numpy()
        cnn_pred = (cnn_probs > 0.6).astype(int)
    results["models"]["Simple CNN"] = compute_dict(y_te, cnn_pred, cnn_time)
    print("Simple CNN:", results["models"]["Simple CNN"])

    # 3. Train TemporalTransformerPredictor on cached SameSceneTemporalSARDataset
    print("Pre-caching temporal tensors in memory...", flush=True)
    def cache_temporal(pairs_list):
        ds = SameSceneTemporalSARDataset(pairs_list, target_size=target_size)
        xs, ys = zip(*[ds[i] for i in range(len(ds))])
        return TensorDataset(torch.stack(xs), torch.stack(ys))

    tt_train_ds = cache_temporal(train_pairs)
    tt_val_ds = cache_temporal(val_pairs)
    tt_test_ds = cache_temporal(test_pairs)

    tt_train_loader = DataLoader(tt_train_ds, batch_size=4, shuffle=True, num_workers=0)
    tt_val_loader = DataLoader(tt_val_ds, batch_size=4, shuffle=False, num_workers=0)
    tt_test_loader = DataLoader(tt_test_ds, batch_size=4, shuffle=False, num_workers=0)

    temporal_model = TemporalTransformerPredictor(
        seq_length=config["data"]["seq_length"],
        embed_dim=config["model"]["transformer_embed_dim"],
        num_heads=config["model"]["transformer_heads"],
        hidden_dim=config["model"]["transformer_hidden_dim"],
        num_layers=config["model"]["transformer_layers"],
        dropout=config["model"]["dropout_rate"],
    ).to(device)
    temporal_model.spatial_encoder.encoder.load_state_dict(
        torch.load("models/encoder.pth", map_location=device, weights_only=True)
    )

    t0 = time.time()
    train_temporal_model(temporal_model, tt_train_loader, tt_val_loader, num_epochs=8, lr=6e-4, device=device)
    tt_time = time.time() - t0

    temporal_model.load_state_dict(torch.load("models/best_temporal_model.pth", map_location=device, weights_only=True))
    temporal_model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for seq_data, target in tt_test_loader:
            out = temporal_model(seq_data.to(device))
            preds = torch.argmax(out, dim=1)
            all_preds.append(preds.cpu())
            all_targets.append(target.cpu())
    all_preds = torch.cat(all_preds)
    all_targets = torch.cat(all_targets)
    iou, acc, prec, rec, f1, dice = calculate_metrics(all_preds, all_targets)
    results["models"]["Temporal Transformer"] = {
        "iou": round(float(iou), 4),
        "dice": round(float(dice), 4),
        "accuracy": round(float(acc), 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1_score": round(float(f1), 4),
        "train_time_s": round(float(tt_time), 2),
    }
    print("Temporal Transformer:", results["models"]["Temporal Transformer"])

    with open("models/metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("Saved real metrics to models/metrics.json")


if __name__ == "__main__":
    main()
