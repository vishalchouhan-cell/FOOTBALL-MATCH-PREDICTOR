import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"

import glob
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, log_loss

from dataset_temporal import load_temporal_splits
from config import (RAW_GLOB, FEATURES_TACTICAL, MODELS_DIR, ASSETS_DIR, RESULTS_DIR,
                    TRAIN_END, VAL_END, SEQUENCE_LENGTH, FORM_WINDOW, set_seed)
from feature_utils import get_match_result

# -------------------------------------------------------------
# 1. 1D Discrete Signal Tensor Builder
# -------------------------------------------------------------

def build_1d_signal_tensors(raw_dir=None, end_train=TRAIN_END, end_val=VAL_END, seq_len=SEQUENCE_LENGTH):
    """
    Format each team's last seq_len matches (config.yaml: sequence_length) as an 8-channel discrete time signal f[n]:
    Channels: [goals_for, goals_against, shots, sot, result_points, is_home, corners, fouls]
    Returns 3D tensors: (batch_size, 8_channels, seq_len_timesteps) for Home and Away.
    """
    pattern = RAW_GLOB if raw_dir is None else os.path.join(raw_dir, "*.csv")
    files = sorted(glob.glob(pattern))
        
    dfs = [pd.read_csv(f) for f in files]
    df = pd.concat(dfs, ignore_index=True)
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
    df = df.sort_values("Date").reset_index(drop=True)
    
    # Load tactical mismatch features (feature_engineering_tactical.py) to allow multimodal fusion
    feat_df = pd.read_csv(FEATURES_TACTICAL)
    feat_df["Date"] = pd.to_datetime(feat_df["Date"])
    tactical_lookup = {}
    for _, r in feat_df.iterrows():
        key = (r["Date"], r["HomeTeam"], r["AwayTeam"])
        tactical_lookup[key] = [r["delta_pc1"], r["delta_pc2"], r["tactical_mismatch"]]
        
    team_history = defaultdict(list)
    
    records = {
        "train": {"home_seq": [], "away_seq": [], "tactical": [], "target": [], "key": []},
        "val":   {"home_seq": [], "away_seq": [], "tactical": [], "target": [], "key": []},
        "test":  {"home_seq": [], "away_seq": [], "tactical": [], "target": [], "key": []}
    }
    
    target_map = {"H": 0, "D": 1, "A": 2}
    
    for _, row in df.iterrows():
        home = row["HomeTeam"]
        away = row["AwayTeam"]
        date = row["Date"]
        key = (date, home, away)
        
        # Warmup: require at least FORM_WINDOW matches per team (zero-padded up to seq_len)
        if len(team_history[home]) >= FORM_WINDOW and len(team_history[away]) >= FORM_WINDOW and key in tactical_lookup:
            split = "train" if date < pd.Timestamp(end_train) else ("val" if date < pd.Timestamp(end_val) else "test")
            
            def get_padded_seq(hist):
                recent = hist[-seq_len:]
                seq = np.zeros((seq_len, 8), dtype=np.float32)
                for i, m in enumerate(recent):
                    # Fill from end so most recent is at index seq_len - 1
                    idx = seq_len - len(recent) + i
                    seq[idx] = [
                        m["gf"] / 5.0,
                        m["ga"] / 5.0,
                        m["shots"] / 25.0,
                        m["sot"] / 12.0,
                        m["pts"] / 3.0,
                        float(m["is_home"]),
                        m["corners"] / 15.0,
                        m["fouls"] / 20.0
                    ]
                return seq.T # Transpose to (8_channels, 10_timesteps)
                
            h_seq = get_padded_seq(team_history[home])
            a_seq = get_padded_seq(team_history[away])
            
            records[split]["home_seq"].append(h_seq)
            records[split]["away_seq"].append(a_seq)
            records[split]["tactical"].append(tactical_lookup[key])
            records[split]["target"].append(target_map[row["FTR"]])
            records[split]["key"].append(key)

        # Update match history
        h_res, a_res = get_match_result(row)
        pts_h = 3 if h_res == "W" else (1 if h_res == "D" else 0)
        pts_a = 3 if a_res == "W" else (1 if a_res == "D" else 0)
        
        team_history[home].append({
            "gf": float(row["FTHG"]), "ga": float(row["FTAG"]),
            "shots": float(row["HS"]), "sot": float(row["HST"]),
            "pts": pts_h, "is_home": 1.0,
            "corners": float(row["HC"]), "fouls": float(row["HF"])
        })
        team_history[away].append({
            "gf": float(row["FTAG"]), "ga": float(row["FTHG"]),
            "shots": float(row["AS"]), "sot": float(row["AST"]),
            "pts": pts_a, "is_home": 0.0,
            "corners": float(row["AC"]), "fouls": float(row["AF"])
        })
        
    dataset = {}
    for s in ["train", "val", "test"]:
        dataset[f"home_{s}"] = torch.tensor(np.array(records[s]["home_seq"]), dtype=torch.float32)
        dataset[f"away_{s}"] = torch.tensor(np.array(records[s]["away_seq"]), dtype=torch.float32)
        dataset[f"tac_{s}"] = torch.tensor(np.array(records[s]["tactical"]), dtype=torch.float32)
        dataset[f"y_{s}"] = torch.tensor(np.array(records[s]["target"]), dtype=torch.long)
        # (Date, HomeTeam, AwayTeam) per row: the row order here is NOT the order of
        # dataset_temporal.load_temporal_splits (matches on the same date can come in a different
        # order), so anything combining the two must join on these keys
        dataset[f"keys_{s}"] = records[s]["key"]

    return dataset

class FootballSignalDataset(Dataset):
    def __init__(self, home_t, away_t, tac_t, y_t):
        self.home_t = home_t
        self.away_t = away_t
        self.tac_t = tac_t
        self.y_t = y_t
        
    def __len__(self):
        return len(self.y_t)
        
    def __getitem__(self, idx):
        return self.home_t[idx], self.away_t[idx], self.tac_t[idx], self.y_t[idx]

# -------------------------------------------------------------
# 2. 1D Temporal CNN Architecture (Lecture Notes p. 2-7)
# -------------------------------------------------------------

class Temporal1DEncoder(nn.Module):
    """
    1D Temporal Convolutional Network extracting learned signal filters.
    Formula from Lecture Notes p. 7:
        N_out = floor((N + 2P - F) / S) + 1
    Layer 1: Conv1d(8, 32, F=3, P=1, S=1) -> N_out = floor((10 + 2 - 3)/1) + 1 = 10
    Pool 1:  MaxPool1d(F=2, S=2)           -> N_out = floor((10 - 2)/2) + 1 = 5
    Layer 2: Conv1d(32, 64, F=3, P=1, S=1)-> N_out = floor((5 + 2 - 3)/1) + 1 = 5
    Pool 2:  AdaptiveAvgPool1d(1)          -> N_out = 1 -> Squeezed to (batch, 64)
    """
    def __init__(self, in_channels=8):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, 32, kernel_size=3, padding=1, stride=1)
        self.bn1 = nn.BatchNorm1d(32)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2)
        
        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1, stride=1)
        self.bn2 = nn.BatchNorm1d(64)
        self.relu2 = nn.ReLU()
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        
    def forward(self, x):
        # x shape: (batch, 8, 10)
        h = self.pool1(self.relu1(self.bn1(self.conv1(x)))) # (batch, 32, 5)
        h = self.relu2(self.bn2(self.conv2(h)))             # (batch, 64, 5)
        out = self.global_pool(h).squeeze(-1)               # (batch, 64)
        return out

class MatchSignalPredictor(nn.Module):
    """
    Siamese 1D Temporal CNN pairing Home and Away teams with Tactical Mismatch features.
    """
    def __init__(self):
        super().__init__()
        self.encoder = Temporal1DEncoder(in_channels=8)
        
        # Combined embedding: [z_home (64), z_away (64), z_home - z_away (64), tactical (3)] = 195
        self.classifier = nn.Sequential(
            nn.Linear(64 * 3 + 3, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.35),
            nn.Linear(64, 3)
        )
        
    def forward(self, h_seq, a_seq, tac):
        z_h = self.encoder(h_seq)
        z_a = self.encoder(a_seq)
        diff = z_h - z_a
        combined = torch.cat([z_h, z_a, diff, tac], dim=1)
        return self.classifier(combined)

# -------------------------------------------------------------
# 3. Denoising Autoencoder Architecture (Lecture Notes p. 9, 10, 13)
# -------------------------------------------------------------

class DenoisingAutoencoder(nn.Module):
    """
    Denoising Autoencoder compressing 25-dim noisy tabular features into a 4-dim latent bottleneck:
    Encoder: 25 -> 16 -> 4 (Latent Space z)
    Decoder: 4 -> 16 -> 25 (Reconstructed clean input x_hat)
    Lecture Notes p. 10: "Autoencoder -> Denoiser: y = x + N -> Denoiser -> y_hat approx x"
    """
    def __init__(self, input_dim=25, latent_dim=4):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.Linear(16, latent_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 16),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.Linear(16, input_dim)
        )
        
    def forward(self, x, noise_std=0.0):
        if noise_std > 0.0 and self.training:
            noise = torch.randn_like(x) * noise_std
            corrupted = x + noise
        else:
            corrupted = x
        z = self.encoder(corrupted)
        reconstructed = self.decoder(z)
        return reconstructed, z

class LatentDAEClassifier(nn.Module):
    """Downstream classifier predicting match outcomes directly from the 4D DAE latent code."""
    def __init__(self, trained_dae):
        super().__init__()
        self.dae_encoder = trained_dae.encoder
        for param in self.dae_encoder.parameters():
            param.requires_grad = False # Freeze pretrained representations
        self.fc = nn.Sequential(
            nn.Linear(4, 16),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(16, 3)
        )
        
    def train(self, mode=True):
        """Only the classifier head trains. The frozen encoder stays in eval mode, so its BatchNorm
        layer keeps the statistics learned during pre-training instead of re-estimating them from
        each classifier batch (no_grad stops gradients, but not BatchNorm's running-mean updates)."""
        super().train(mode)
        self.dae_encoder.eval()
        return self

    def forward(self, x):
        with torch.no_grad():
            z = self.dae_encoder(x)
        return self.fc(z)

# -------------------------------------------------------------
# 4. Training Loops & Visualization
# -------------------------------------------------------------

def train_temporal_cnn(tensors, assets_dir, models_dir, epochs=40, batch_size=32):
    print("\n" + "="*55)
    print("1. Training 1D Temporal CNN (Temporal ConvNet on Signal Banks)")
    print("="*55)
    
    train_ds = FootballSignalDataset(tensors["home_train"], tensors["away_train"], tensors["tac_train"], tensors["y_train"])
    val_ds   = FootballSignalDataset(tensors["home_val"], tensors["away_val"], tensors["tac_val"], tensors["y_val"])
    test_ds  = FootballSignalDataset(tensors["home_test"], tensors["away_test"], tensors["tac_test"], tensors["y_test"])
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader  = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    
    model = MatchSignalPredictor()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=4)
    
    train_losses, val_losses, val_accuracies = [], [], []
    best_val_loss = float("inf")
    best_model_path = os.path.join(models_dir, "temporal_1d_cnn.pth")
    
    for epoch in range(epochs):
        model.train()
        total_tr_loss = 0.0
        for h_b, a_b, tac_b, y_b in train_loader:
            optimizer.zero_grad()
            out = model(h_b, a_b, tac_b)
            loss = criterion(out, y_b)
            loss.backward()
            optimizer.step()
            total_tr_loss += loss.item() * len(y_b)
            
        avg_tr_loss = total_tr_loss / len(train_ds)
        
        # Validation pass
        model.eval()
        total_val_loss = 0.0
        val_preds, val_targets = [], []
        with torch.no_grad():
            for h_b, a_b, tac_b, y_b in val_loader:
                out = model(h_b, a_b, tac_b)
                loss = criterion(out, y_b)
                total_val_loss += loss.item() * len(y_b)
                preds = torch.argmax(out, dim=1)
                val_preds.extend(preds.cpu().numpy())
                val_targets.extend(y_b.cpu().numpy())
                
        avg_val_loss = total_val_loss / len(val_ds)
        val_acc = accuracy_score(val_targets, val_preds)
        scheduler.step(avg_val_loss)
        
        train_losses.append(avg_tr_loss)
        val_losses.append(avg_val_loss)
        val_accuracies.append(val_acc)
        
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), best_model_path)
            
        if (epoch + 1) % 5 == 0 or epoch == epochs - 1:
            print(f"Epoch {epoch+1:02d}/{epochs} | Train Loss: {avg_tr_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val Acc: {val_acc:.4f}")
            
    # Load best model for testing
    model.load_state_dict(torch.load(best_model_path))
    model.eval()
    
    def evaluate_dl_model(loader, ds_len):
        all_preds, all_probs, all_targets = [], [], []
        with torch.no_grad():
            for h_b, a_b, tac_b, y_b in loader:
                out = model(h_b, a_b, tac_b)
                prob = torch.softmax(out, dim=1, dtype=torch.float64)  # float64: rows sum to 1 for log_loss
                preds = torch.argmax(prob, dim=1)
                all_probs.extend(prob.cpu().numpy())
                all_preds.extend(preds.cpu().numpy())
                all_targets.extend(y_b.cpu().numpy())
        acc = accuracy_score(all_targets, all_preds)
        f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)
        draw_f1 = f1_score(np.array(all_targets) == 1, np.array(all_preds) == 1, zero_division=0)
        loss = log_loss(all_targets, all_probs)
        return {"accuracy": round(acc, 4), "macro_f1": round(f1, 4), "draw_f1": round(draw_f1, 4), "log_loss": round(loss, 4)}
        
    eval_tr = evaluate_dl_model(train_loader, len(train_ds))
    eval_val = evaluate_dl_model(val_loader, len(val_ds))
    eval_te = evaluate_dl_model(test_loader, len(test_ds))
    
    print(f"\n1D-CNN Final Results:")
    print(f"  Train Acc: {eval_tr['accuracy']:.4f} | Loss: {eval_tr['log_loss']}")
    print(f"  Val   Acc: {eval_val['accuracy']:.4f} | Macro F1: {eval_val['macro_f1']:.4f} | Draw F1: {eval_val['draw_f1']:.4f} | Loss: {eval_val['log_loss']}")
    print(f"  Test  Acc: {eval_te['accuracy']:.4f} | Macro F1: {eval_te['macro_f1']:.4f} | Draw F1: {eval_te['draw_f1']:.4f} | Loss: {eval_te['log_loss']}")
    
    # Plot 1D-CNN Training Curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    ax1.plot(range(1, epochs + 1), train_losses, label="Train Loss", color="#1f77b4", linewidth=2)
    ax1.plot(range(1, epochs + 1), val_losses, label="Validation Loss", color="#d62728", linewidth=2)
    ax1.set_title("1D-CNN Cross-Entropy Loss Convergence", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Epoch", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Loss", fontsize=10, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(frameon=True)
    
    ax2.plot(range(1, epochs + 1), [a * 100 for a in val_accuracies], color="#2ca02c", linewidth=2.2)
    ax2.set_title("Validation Accuracy (%) Across Epochs", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Epoch", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Accuracy (%)", fontsize=10, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.5)
    
    plt.suptitle("1D Temporal Convolutional Neural Network Training Dynamics", fontsize=13, fontweight="bold")
    plt.tight_layout()
    curve_path = os.path.join(assets_dir, "temporal_cnn_training_curves.png")
    plt.savefig(curve_path, dpi=200)
    plt.close()
    print(f"Saved 1D-CNN curves to {curve_path}")
    
    # Plot Learned 1D Filter Responses (Layer 1 Conv Weights)
    conv1_weights = model.encoder.conv1.weight.data.cpu().numpy() # Shape: (32_filters, 8_channels, 3_kernel)
    plt.figure(figsize=(10, 5.5))
    plt.imshow(conv1_weights[:12, :, 1], cmap="viridis", aspect="auto")
    plt.colorbar(label="Learned Filter Weight Amplitude")
    channel_labels = ["GF", "GA", "Shots", "SoT", "Pts", "Home", "Corn", "Fouls"]
    plt.xticks(range(8), channel_labels, fontsize=9.5, fontweight="bold")
    plt.yticks(range(12), [f"Filter {i+1}" for i in range(12)], fontsize=9)
    plt.xlabel("Input Signal Channels (Match Performance Dynamics)", fontsize=11, fontweight="bold")
    plt.ylabel("Learned 1D Convolutional Filters (Sample 12/32)", fontsize=11, fontweight="bold")
    plt.title("Learned 1D Temporal Convolutional Filter Responses (Lecture Notes p. 6–8)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    filter_path = os.path.join(assets_dir, "temporal_filter_responses.png")
    plt.savefig(filter_path, dpi=200)
    plt.close()
    print(f"Saved Filter responses to {filter_path}")
    
    return model, eval_tr, eval_val, eval_te

def train_denoising_autoencoder(splits, assets_dir, models_dir, epochs=50, noise_std=0.25):
    print("\n" + "="*55)
    print("2. Training Denoising Autoencoder (DAE) in PyTorch (Notes p. 9, 10, 13)")
    print("="*55)
    
    X_train = torch.tensor(splits["X_train"], dtype=torch.float32)
    X_val   = torch.tensor(splits["X_val"], dtype=torch.float32)
    X_test  = torch.tensor(splits["X_test"], dtype=torch.float32)
    y_train = torch.tensor(splits["y_train"], dtype=torch.long)
    y_val   = torch.tensor(splits["y_val"], dtype=torch.long)
    y_test  = torch.tensor(splits["y_test"], dtype=torch.long)
    
    train_loader = DataLoader(X_train, batch_size=32, shuffle=True)
    val_loader   = DataLoader(X_val, batch_size=32, shuffle=False)
    
    dae = DenoisingAutoencoder(input_dim=25, latent_dim=4)
    optimizer = torch.optim.Adam(dae.parameters(), lr=0.005, weight_decay=1e-4)
    criterion = nn.MSELoss()
    
    tr_recon_losses, val_recon_losses = [], []
    best_dae_loss = float("inf")
    dae_path = os.path.join(models_dir, "denoising_autoencoder.pth")
    
    for epoch in range(epochs):
        dae.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            recon, z = dae(batch, noise_std=noise_std)
            loss = criterion(recon, batch) # Reconstruct clean original batch!
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch)
            
        avg_loss = total_loss / len(X_train)
        
        # Validation
        dae.eval()
        total_val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                recon, z = dae(batch, noise_std=0.0)
                loss = criterion(recon, batch)
                total_val_loss += loss.item() * len(batch)
        avg_val_loss = total_val_loss / len(X_val)
        
        tr_recon_losses.append(avg_loss)
        val_recon_losses.append(avg_val_loss)
        
        if avg_val_loss < best_dae_loss:
            best_dae_loss = avg_val_loss
            torch.save(dae.state_dict(), dae_path)
            
        if (epoch + 1) % 10 == 0 or epoch == epochs - 1:
            print(f"DAE Epoch {epoch+1:02d}/{epochs} | Train Recon MSE: {avg_loss:.4f} | Val Recon MSE: {avg_val_loss:.4f}")
            
    # Plot DAE Reconstruction Convergence
    plt.figure(figsize=(9, 5))
    plt.plot(range(1, epochs + 1), tr_recon_losses, label=r"Corrupted Training Loss ($\sigma=0.25$)", color="#1f77b4", linewidth=2)
    plt.plot(range(1, epochs + 1), val_recon_losses, label="Clean Validation Reconstruction MSE", color="#2ca02c", linewidth=2.2)
    plt.title("Denoising Autoencoder (DAE) Reconstruction Convergence (25D -> 4D -> 25D)", fontsize=12, fontweight="bold")
    plt.xlabel("Epoch", fontsize=11, fontweight="bold")
    plt.ylabel("Mean Squared Error (MSE)", fontsize=11, fontweight="bold")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(frameon=True)
    plt.tight_layout()
    dae_plot_path = os.path.join(assets_dir, "dae_reconstruction_convergence.png")
    plt.savefig(dae_plot_path, dpi=200)
    plt.close()
    print(f"Saved DAE reconstruction curve to {dae_plot_path}")
    
    # 2.2 Train downstream classifier on 4D Latent Bottleneck representations
    print("\nTraining Downstream Classifier on 4D DAE Latent Space...")
    dae.load_state_dict(torch.load(dae_path))
    dae_clf = LatentDAEClassifier(dae)
    optimizer_clf = torch.optim.Adam(dae_clf.fc.parameters(), lr=0.01)
    crit_clf = nn.CrossEntropyLoss()
    
    for epoch in range(35):
        dae_clf.train()
        optimizer_clf.zero_grad()
        out = dae_clf(X_train)
        loss = crit_clf(out, y_train)
        loss.backward()
        optimizer_clf.step()
        
    dae_clf.eval()
    with torch.no_grad():
        out_tr = dae_clf(X_train)
        out_val = dae_clf(X_val)
        out_te = dae_clf(X_test)
        
        prob_tr = torch.softmax(out_tr, dim=1, dtype=torch.float64).numpy()
        prob_val = torch.softmax(out_val, dim=1, dtype=torch.float64).numpy()
        prob_te = torch.softmax(out_te, dim=1, dtype=torch.float64).numpy()
        
        pred_tr = np.argmax(prob_tr, axis=1)
        pred_val = np.argmax(prob_val, axis=1)
        pred_te = np.argmax(prob_te, axis=1)
        
    eval_tr = {
        "accuracy": round(accuracy_score(y_train.numpy(), pred_tr), 4),
        "log_loss": round(log_loss(y_train.numpy(), prob_tr), 4)
    }
    eval_val = {
        "accuracy": round(accuracy_score(y_val.numpy(), pred_val), 4),
        "macro_f1": round(f1_score(y_val.numpy(), pred_val, average="macro", zero_division=0), 4),
        "draw_f1": round(f1_score(y_val.numpy() == 1, pred_val == 1, zero_division=0), 4),
        "log_loss": round(log_loss(y_val.numpy(), prob_val), 4)
    }
    eval_te = {
        "accuracy": round(accuracy_score(y_test.numpy(), pred_te), 4),
        "macro_f1": round(f1_score(y_test.numpy(), pred_te, average="macro", zero_division=0), 4),
        "draw_f1": round(f1_score(y_test.numpy() == 1, pred_te == 1, zero_division=0), 4),
        "log_loss": round(log_loss(y_test.numpy(), prob_te), 4)
    }
    
    print(f"DAE Latent Classifier (4D Compressed Bottleneck):")
    print(f"  Train Acc: {eval_tr['accuracy']:.4f} | Loss: {eval_tr['log_loss']}")
    print(f"  Val   Acc: {eval_val['accuracy']:.4f} | Macro F1: {eval_val['macro_f1']:.4f} | Draw F1: {eval_val['draw_f1']:.4f} | Loss: {eval_val['log_loss']}")
    print(f"  Test  Acc: {eval_te['accuracy']:.4f} | Macro F1: {eval_te['macro_f1']:.4f} | Draw F1: {eval_te['draw_f1']:.4f} | Loss: {eval_te['log_loss']}")
    
    return dae, dae_clf, eval_tr, eval_val, eval_te

def main():
    assets_dir = ASSETS_DIR
    models_dir = MODELS_DIR
    os.makedirs(assets_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    set_seed()
    
    # 1. 1D Signal Tensors
    tensors = build_1d_signal_tensors()
    print("1D Discrete Signal Tensors Constructed:")
    print(f"  Train: Home={tensors['home_train'].shape}, Away={tensors['away_train'].shape}, Tactical={tensors['tac_train'].shape}")
    print(f"  Val:   Home={tensors['home_val'].shape}, Away={tensors['away_val'].shape}, Tactical={tensors['tac_val'].shape}")
    print(f"  Test:  Home={tensors['home_test'].shape}, Away={tensors['away_test'].shape}, Tactical={tensors['tac_test'].shape}")
    
    # 2. 1D Temporal CNN
    cnn_model, cnn_tr, cnn_val, cnn_te = train_temporal_cnn(tensors, assets_dir, models_dir)
    
    # 3. Denoising Autoencoder
    splits = load_temporal_splits(include_tactical=True)
    dae_model, dae_clf, dae_tr, dae_val, dae_te = train_denoising_autoencoder(splits, assets_dir, models_dir)
    
    # 4. Compile 1D-CNN & Autoencoder Summary Table
    summary_rows = [
        {
            "Model Architecture": "1D Temporal CNN (Temporal ConvNet)",
            "Paradigm": "Discrete Convolution (f * g)[n] & Siamese Filter Banks",
            "Input Representation": "1D Signal Bank (8 channels x 10 matches)",
            "Train Acc": cnn_tr["accuracy"],
            "Val Acc": cnn_val["accuracy"],
            "Test Acc": cnn_te["accuracy"],
            "Macro F1": cnn_te["macro_f1"],
            "Draw F1": cnn_te["draw_f1"],
            "Log-Loss": cnn_te["log_loss"]
        },
        {
            "Model Architecture": "Denoising Autoencoder (DAE) + Classifier",
            "Paradigm": "Unsupervised Denoising (25D -> 4D Bottleneck)",
            "Input Representation": "4-Dimensional Latent Bottleneck Vector z",
            "Train Acc": dae_tr["accuracy"],
            "Val Acc": dae_val["accuracy"],
            "Test Acc": dae_te["accuracy"],
            "Macro F1": dae_te["macro_f1"],
            "Draw F1": dae_te["draw_f1"],
            "Log-Loss": dae_te["log_loss"]
        }
    ]
    
    df_summary = pd.DataFrame(summary_rows)
    print("\n" + "="*55)
    print("1D-CNN & AUTOENCODER BENCHMARK TABLE")
    print("="*55)
    print(df_summary.to_string(index=False))
    
    # Save artifacts
    results_path = os.path.join(RESULTS_DIR, "cnn_autoencoder.csv")
    df_summary.to_csv(results_path, index=False)
    joblib.dump(dae_clf, os.path.join(models_dir, "dae_latent_classifier.pkl"))
    print(f"\nModels saved to {models_dir}; results table saved to {results_path}")

if __name__ == "__main__":
    main()

