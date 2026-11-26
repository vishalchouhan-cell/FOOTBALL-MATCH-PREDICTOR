import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"

import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.model_selection import KFold, cross_val_predict

import metrics as M
from dataset_temporal import load_temporal_splits
from train_cnn_autoencoder import build_1d_signal_tensors, FootballSignalDataset, MatchSignalPredictor
from config import MODELS_DIR, ASSETS_DIR, RESULTS_DIR, VAL_END, set_seed

# -------------------------------------------------------------
# 1. Bi-LSTM with Temporal Attention Architecture (Lecture Notes p. 8, 10-12, 14)
# -------------------------------------------------------------

class TemporalAttention(nn.Module):
    """
    Temporal Attention Mechanism (Lecture Notes p. 10 & 12).
    u_t = tanh(W_h * h_t + b)
    alpha_t = softmax(w^T * u_t)
    context = sum(alpha_t * h_t)
    """
    def __init__(self, hidden_dim):
        super().__init__()
        self.proj = nn.Linear(hidden_dim, hidden_dim // 2)
        self.v = nn.Linear(hidden_dim // 2, 1, bias=False)
        
    def forward(self, h):
        # h shape: (batch, seq_len=10, hidden_dim=64)
        u = torch.tanh(self.proj(h)) # (batch, 10, 32)
        scores = self.v(u)           # (batch, 10, 1)
        alpha = torch.softmax(scores, dim=1) # (batch, 10, 1)
        context = torch.sum(alpha * h, dim=1) # (batch, 64)
        return context, alpha.squeeze(-1) # (batch, 64), (batch, 10)

class BiLSTMAttentionEncoder(nn.Module):
    """
    Shared Siamese Bidirectional LSTM encoder with Temporal Attention.
    """
    def __init__(self, in_features=8, hidden_dim=32, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=in_features,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.attention = TemporalAttention(hidden_dim=hidden_dim * 2) # 32 * 2 = 64
        
    def forward(self, x):
        # x input is (batch, 8_channels, 10_timesteps) -> permute to (batch, 10, 8)
        x_seq = x.permute(0, 2, 1)
        h_seq, _ = self.lstm(x_seq) # (batch, 10, 64)
        context, alpha = self.attention(h_seq) # (batch, 64), (batch, 10)
        return context, alpha

class MatchBiLSTMAttentionPredictor(nn.Module):
    """
    Full Siamese Bi-LSTM + Attention predictor for football matches.
    """
    def __init__(self):
        super().__init__()
        self.encoder = BiLSTMAttentionEncoder(in_features=8, hidden_dim=32, num_layers=2, dropout=0.25)
        
        # Combined embedding: [c_home (64), c_away (64), c_home - c_away (64), tactical (3)] = 195
        self.classifier = nn.Sequential(
            nn.Linear(64 * 3 + 3, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 3)
        )
        
    def forward(self, h_seq, a_seq, tac):
        c_h, alpha_h = self.encoder(h_seq)
        c_a, alpha_a = self.encoder(a_seq)
        diff = c_h - c_a
        combined = torch.cat([c_h, c_a, diff, tac], dim=1)
        logits = self.classifier(combined)
        return logits, alpha_h, alpha_a

# -------------------------------------------------------------
# 2. Training Loop for Bi-LSTM + Attention
# -------------------------------------------------------------

def train_bilstm_attention(tensors, assets_dir, models_dir, epochs=35, batch_size=32):
    print("\n" + "="*55)
    print("1. Training Bi-LSTM with Temporal Attention (Notes p. 8, 10-12, 14)")
    print("="*55)
    
    train_ds = FootballSignalDataset(tensors["home_train"], tensors["away_train"], tensors["tac_train"], tensors["y_train"])
    val_ds   = FootballSignalDataset(tensors["home_val"], tensors["away_val"], tensors["tac_val"], tensors["y_val"])
    test_ds  = FootballSignalDataset(tensors["home_test"], tensors["away_test"], tensors["tac_test"], tensors["y_test"])
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    # same training rows in their fixed order, for the final evaluation: the probabilities feed the
    # stacking ensemble row by row, so they must not come from the shuffled loader
    train_eval_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=False)
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader  = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model = MatchBiLSTMAttentionPredictor()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=4)
    
    train_losses, val_losses, val_accs = [], [], []
    best_val_loss = float("inf")
    best_path = os.path.join(models_dir, "bilstm_attention.pth")
    
    for epoch in range(epochs):
        model.train()
        total_tr_loss = 0.0
        for h_b, a_b, tac_b, y_b in train_loader:
            optimizer.zero_grad()
            logits, _, _ = model(h_b, a_b, tac_b)
            loss = criterion(logits, y_b)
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
                logits, _, _ = model(h_b, a_b, tac_b)
                loss = criterion(logits, y_b)
                total_val_loss += loss.item() * len(y_b)
                preds = torch.argmax(logits, dim=1)
                val_preds.extend(preds.cpu().numpy())
                val_targets.extend(y_b.cpu().numpy())
                
        avg_val_loss = total_val_loss / len(val_ds)
        val_acc = accuracy_score(val_targets, val_preds)
        scheduler.step(avg_val_loss)
        
        train_losses.append(avg_tr_loss)
        val_losses.append(avg_val_loss)
        val_accs.append(val_acc)
        
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), best_path)
            
        if (epoch + 1) % 5 == 0 or epoch == epochs - 1:
            print(f"Epoch {epoch+1:02d}/{epochs} | Train Loss: {avg_tr_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val Acc: {val_acc:.4f}")
            
    # Load best model for evaluation
    model.load_state_dict(torch.load(best_path))
    model.eval()
    
    def evaluate_bilstm(loader):
        all_preds, all_probs, all_targets, all_alphas_h, all_alphas_a = [], [], [], [], []
        with torch.no_grad():
            for h_b, a_b, tac_b, y_b in loader:
                logits, a_h, a_a = model(h_b, a_b, tac_b)
                prob = torch.softmax(logits, dim=1, dtype=torch.float64)  # float64: rows sum to 1 for log_loss
                preds = torch.argmax(prob, dim=1)
                all_probs.extend(prob.cpu().numpy())
                all_preds.extend(preds.cpu().numpy())
                all_targets.extend(y_b.cpu().numpy())
                all_alphas_h.extend(a_h.cpu().numpy())
                all_alphas_a.extend(a_a.cpu().numpy())
        acc = accuracy_score(all_targets, all_preds)
        f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)
        draw_f1 = f1_score(np.array(all_targets) == 1, np.array(all_preds) == 1, zero_division=0)
        loss = log_loss(all_targets, all_probs)
        return {"accuracy": round(acc, 4), "macro_f1": round(f1, 4), "draw_f1": round(draw_f1, 4), "log_loss": round(loss, 4)}, \
               np.array(all_probs), np.array(all_alphas_h), np.array(all_alphas_a)
               
    eval_tr, tr_probs, _, _ = evaluate_bilstm(train_eval_loader)
    eval_val, val_probs, val_alpha_h, val_alpha_a = evaluate_bilstm(val_loader)
    eval_te, te_probs, te_alpha_h, te_alpha_a = evaluate_bilstm(test_loader)
    
    print(f"\nBi-LSTM + Attention Final Results:")
    print(f"  Train Acc: {eval_tr['accuracy']:.4f} | Loss: {eval_tr['log_loss']}")
    print(f"  Val   Acc: {eval_val['accuracy']:.4f} | Macro F1: {eval_val['macro_f1']:.4f} | Draw F1: {eval_val['draw_f1']:.4f} | Loss: {eval_val['log_loss']}")
    print(f"  Test  Acc: {eval_te['accuracy']:.4f} | Macro F1: {eval_te['macro_f1']:.4f} | Draw F1: {eval_te['draw_f1']:.4f} | Loss: {eval_te['log_loss']}")
    
    # Plot Training Curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    ax1.plot(range(1, epochs + 1), train_losses, label="Train Loss", color="#1f77b4", linewidth=2)
    ax1.plot(range(1, epochs + 1), val_losses, label="Validation Loss", color="#d62728", linewidth=2)
    ax1.set_title("Bi-LSTM + Attention Loss Convergence", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Epoch", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Cross-Entropy Loss", fontsize=10, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(frameon=True)
    
    ax2.plot(range(1, epochs + 1), [a * 100 for a in val_accs], color="#2ca02c", linewidth=2.2)
    ax2.set_title("Validation Accuracy (%) Across Epochs", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Epoch", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Accuracy (%)", fontsize=10, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.5)
    
    plt.suptitle("Bidirectional LSTM with Temporal Attention Training Dynamics", fontsize=13, fontweight="bold")
    plt.tight_layout()
    curve_path = os.path.join(assets_dir, "bilstm_attention_training_curves.png")
    plt.savefig(curve_path, dpi=200)
    plt.close()
    print(f"Saved Bi-LSTM curves to {curve_path}")
    
    return model, eval_tr, eval_val, eval_te, tr_probs, val_probs, te_probs, te_alpha_h, te_alpha_a

# -------------------------------------------------------------
# 3. Attention Saliency Visualization
# -------------------------------------------------------------

def plot_attention_saliency(alphas_h, alphas_a, assets_dir):
    """
    Plot Attention Weights alpha_1, ..., alpha_10 across past 10 matches.
    """
    print("\n" + "="*55)
    print("2. Plotting Attention Saliency Weights alpha_1 to alpha_10")
    print("="*55)
    
    # Mean attention profile across all test fixtures
    mean_alpha_h = np.mean(alphas_h, axis=0)
    mean_alpha_a = np.mean(alphas_a, axis=0)
    
    n = len(mean_alpha_h)  # sequence length (config.yaml: sequence_length)
    matches_back = [f"t-{n-i}" for i in range(n)] # t-n, ..., t-1 (most recent)
    
    plt.figure(figsize=(11, 5.5))
    x = np.arange(n)
    width = 0.35
    
    plt.bar(x - width/2, mean_alpha_h, width, label="Home Team Past Match Saliency", color="#1f77b4", alpha=0.85)
    plt.bar(x + width/2, mean_alpha_a, width, label="Away Team Past Match Saliency", color="#e6550d", alpha=0.85)
    
    # Uniform baseline line (1/n)
    plt.axhline(1 / n, color="gray", linestyle="--", label=f"Uniform Attention Baseline (1/{n} = {1/n:.2f})")
    
    plt.xlabel(f"Historical Match Sequence (from t-{n} to most recent t-1)", fontsize=11, fontweight="bold")
    plt.ylabel(r"Attention Saliency Weight $\alpha_t = \text{softmax}(w^T \tanh(W_h h_t + b))$", fontsize=11, fontweight="bold")
    plt.title(f"Learned Temporal Attention Saliency Across Past {n} Matches (Lecture Notes p. 10–12)", fontsize=12, fontweight="bold")
    plt.xticks(x, matches_back, fontsize=10, fontweight="bold")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(frameon=True, loc="upper left")
    plt.tight_layout()
    
    attn_path = os.path.join(assets_dir, "attention_saliency_weights.png")
    plt.savefig(attn_path, dpi=200)
    plt.close()
    print(f"Saved Attention Saliency Weights plot to {attn_path}")

# -------------------------------------------------------------
# 4. Multi-Paradigm Stacking / Soft-Voting Meta-Ensemble
# -------------------------------------------------------------

def evaluate_ranked_probability_score(y_true, y_prob):
    """Mean Ranked Probability Score for the ordered outcomes home (0) > draw (1) > away (2):
    RPS = 1/(K-1) * sum_{k=1}^{K-1} (CDF_pred(k) - CDF_true(k))^2, the same metric
    (src/metrics.py) as the walk-forward evaluation."""
    return round(float(M.rps_per_match(np.asarray(y_true), np.asarray(y_prob, dtype=float)).mean()), 4)


def score_probabilities(y_true, y_prob):
    """Accuracy, macro F1, draw F1, log-loss and RPS of one set of probability forecasts."""
    y_true = np.asarray(y_true)
    preds = np.argmax(y_prob, axis=1)
    return {
        "accuracy": round(accuracy_score(y_true, preds), 4),
        "macro_f1": round(f1_score(y_true, preds, average="macro", zero_division=0), 4),
        "draw_f1": round(f1_score(y_true == 1, preds == 1, zero_division=0), 4),
        "log_loss": round(log_loss(y_true, y_prob, labels=[0, 1, 2]), 4),
        "rps": evaluate_ranked_probability_score(y_true, y_prob),
    }


def align_to_sequences(splits, tensors, part):
    """For one split ("train", "val" or "test"): the row of the tabular data (dataset_temporal.py)
    holding each row of the sequence tensors (train_cnn_autoencoder.py), matched on
    (Date, HomeTeam, AwayTeam), plus the labels in tensor order.

    The two inputs are built from different files and sorted separately, so matches played on the
    same date can come in a different order; stacking them by position would pair one match's
    XGBoost forecast with another match's CNN/LSTM forecast and label."""
    position = {key: i for i, key in enumerate(splits[f"keys_{part}"])}
    keys = tensors[f"keys_{part}"]
    unmatched = sum(key not in position for key in keys)
    if unmatched or len(keys) != len(position):
        raise ValueError(f"{part}: tabular and sequence data hold different matches "
                         f"({len(position)} vs {len(keys)} rows, {unmatched} not found)")
    order = np.array([position[key] for key in keys])
    y = tensors[f"y_{part}"].numpy()
    if not np.array_equal(np.asarray(splits[f"y_{part}"])[order], y):
        raise ValueError(f"{part}: results disagree after matching rows by date and teams")
    return order, y


def run_stacking_ensemble(splits, tensors, bilstm_probs, assets_dir, models_dir):
    print("\n" + "="*55)
    print("3. Building Multi-Paradigm Stacking / Meta-Ensemble")
    print("="*55)

    # 1. XGBoost (trained by train_boosting_models.py) on the tabular features
    xgb_model = joblib.load(os.path.join(models_dir, "xgboost_best.pkl"))

    # 2. 1D Temporal CNN (trained by train_cnn_autoencoder.py) on the sequence tensors
    cnn_model = MatchSignalPredictor()
    cnn_model.load_state_dict(torch.load(os.path.join(models_dir, "temporal_1d_cnn.pth")))
    cnn_model.eval()

    def get_cnn_probs(part):
        with torch.no_grad():
            logits = cnn_model(tensors[f"home_{part}"], tensors[f"away_{part}"], tensors[f"tac_{part}"])
            return torch.softmax(logits, dim=1, dtype=torch.float64).cpu().numpy()

    # 3. Level-1 meta-features [P_XGB (3), P_CNN (3), P_LSTM (3)] per match, all in the row order of
    #    the sequence tensors (the Bi-LSTM probabilities passed in are already in that order)
    Z, y = {}, {}
    for part, lstm_probs in zip(("train", "val", "test"), bilstm_probs):
        order, y[part] = align_to_sequences(splits, tensors, part)
        xgb_probs = xgb_model.predict_proba(splits[f"X_{part}"])[order]
        Z[part] = np.hstack([xgb_probs, get_cnn_probs(part), lstm_probs])
        moved = int((order != np.arange(len(order))).sum())
        print(f"  {part}: {len(order)} matches ({moved} tabular rows re-ordered to match the sequence data)")

    # 4. Level-2 meta-classifier (regularised logistic regression on the level-1 probabilities).
    #    It is fitted on the validation season, because the base models' training-set probabilities
    #    are in-sample. Its validation score is therefore computed out-of-fold (5 consecutive blocks
    #    of the season), never on the matches it was fitted on.
    meta_clf = LogisticRegression(C=0.8, max_iter=500, random_state=42)
    stack_val_probs = cross_val_predict(meta_clf, Z["val"], y["val"], cv=KFold(n_splits=5),
                                        method="predict_proba")
    meta_clf.fit(Z["val"], y["val"])
    stack_eval = {"train": score_probabilities(y["train"], meta_clf.predict_proba(Z["train"])),
                  "val": score_probabilities(y["val"], stack_val_probs),
                  "test": score_probabilities(y["test"], meta_clf.predict_proba(Z["test"]))}

    # 5. Simple soft-voting average of the three models (nothing fitted)
    def soft_vote(z):
        p = (z[:, 0:3] + z[:, 3:6] + z[:, 6:9]) / 3.0
        return p / p.sum(axis=1, keepdims=True)   # XGBoost's float32 rows sum to 1 only roughly
    soft_eval = {part: score_probabilities(y[part], soft_vote(Z[part])) for part in Z}

    weights = pd.DataFrame(meta_clf.coef_, index=["home", "draw", "away"],
                           columns=[f"{m}_{o}" for m in ("xgb", "cnn", "lstm") for o in ("h", "d", "a")])
    print("\nMeta-model weights (rows: outcome; columns: model_probability):")
    print(weights.round(2).to_string())
    for name, ev in (("Stacking Meta-Ensemble", stack_eval), ("Simple Soft-Voting Average", soft_eval)):
        print(f"\n{name} Results:")
        for part, label in (("train", "Train"), ("val", "Val  "), ("test", "Test ")):
            e = ev[part]
            print(f"  {label} Acc: {e['accuracy']:.4f} | Macro F1: {e['macro_f1']:.4f} | "
                  f"Draw F1: {e['draw_f1']:.4f} | Log-Loss: {e['log_loss']} | RPS: {e['rps']}")
    print("  (stacking Val = out-of-fold on the validation season; Train = in-sample base-model probabilities)")

    # Save Stacking Meta Model
    meta_path = os.path.join(models_dir, "stacking_meta_model.pkl")
    joblib.dump(meta_clf, meta_path)
    print(f"Saved Stacking Meta-Learner to {meta_path}")

    return meta_clf, stack_eval, soft_eval, y

# -------------------------------------------------------------
# 5. Master Multi-Paradigm Comparison Chart
# -------------------------------------------------------------

# results file -> column holding the model name (the files are written by the four course scripts)
COURSE_RESULTS = [("classical_models.csv", "Model"), ("boosting_models.csv", "Model"),
                  ("cnn_autoencoder.csv", "Model Architecture"), ("lstm_stacking.csv", "Model Architecture")]
SHORT_NAMES = {
    "Decision Tree (Pruned)": "Decision Tree", "Support Vector Machine (Linear)": "Linear SVM",
    "Support Vector Machine (RBF)": "RBF SVM", "Random Forest (Bagging + OOB)": "Random Forest",
    "Logistic Regression (Multinomial)": "Logistic Regression", "AdaBoost (SAMME)": "AdaBoost",
    "Gradient Boosting (GBM)": "Gradient Boosting", "1D Temporal CNN (Temporal ConvNet)": "1D-CNN (Temporal)",
    "Denoising Autoencoder (DAE) + Classifier": "Autoencoder + Classifier",
    "Bi-LSTM + Temporal Attention": "Bi-LSTM + Attention",
    "Multi-Paradigm Stacking Meta-Ensemble": "Stacking Meta-Ensemble",
    "Simple Soft-Voting Average Ensemble": "Soft-Voting Average",
    "Baseline: Class Frequencies": "Class-frequency baseline (always a home win)",
}


def course_results():
    """Test accuracy and macro F1 of every course model, read from the results files (no numbers
    are typed in here, so the chart always matches the tables)."""
    rows = []
    for fname, name_col in COURSE_RESULTS:
        path = os.path.join(RESULTS_DIR, fname)
        if not os.path.exists(path):
            print(f"  (skipping {fname}: run the script that writes it first)")
            continue
        for _, r in pd.read_csv(path).iterrows():
            rows.append({"model": r[name_col], "label": SHORT_NAMES.get(r[name_col], r[name_col]),
                         "test_acc": r["Test Acc"], "macro_f1": r["Macro F1"]})
    return pd.DataFrame(rows)


def plot_master_paradigm_comparison(assets_dir, models_dir=None):
    """
    Generate master publication-quality comparison chart benchmarking
    all model families (classical, boosting, 1D-CNN/autoencoder, Bi-LSTM/stacking),
    with the class-frequency baseline (always predict the most common result) as a reference line.
    """
    print("\n" + "="*55)
    print("4. Plotting Master Multi-Paradigm Comparison Chart")
    print("="*55)

    res = course_results()
    is_base = res["model"].str.startswith("Baseline")
    base, res = res[is_base], res[~is_base].iloc[::-1]   # first model at the top

    y = np.arange(len(res))
    height = 0.38

    plt.figure(figsize=(12, 0.55 * len(res) + 2.2))
    plt.barh(y + height/2, res["test_acc"] * 100, height, label="Test Accuracy (%)", color="#1f77b4", alpha=0.85)
    plt.barh(y - height/2, res["macro_f1"] * 100, height, label="Test Macro F1 (%)", color="#2ca02c", alpha=0.85)
    for _, b in base.iterrows():
        plt.axvline(b["test_acc"] * 100, color="#d62728", linestyle="--", linewidth=1.5,
                    label=f"{b['label']}: test accuracy {b['test_acc']:.1%}")

    plt.yticks(y, res["label"], fontsize=10, fontweight="bold")
    plt.xlabel(f"Percentage Score (%) on the Held-Out Test Set (matches from {VAL_END})", fontsize=11, fontweight="bold")
    plt.title("Master Benchmark Across All Course Paradigms (Classical vs. Ensembles vs. Deep Sequence vs. Stacking)", fontsize=12, fontweight="bold")
    plt.grid(True, axis="x", linestyle=":", alpha=0.6)
    # legend below the axes, so it never covers a bar
    plt.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, fontsize=10)
    plt.tight_layout()

    master_plot_path = os.path.join(assets_dir, "master_paradigm_comparison.png")
    plt.savefig(master_plot_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved Master Paradigm comparison chart to {master_plot_path}")

def main():
    assets_dir = ASSETS_DIR
    models_dir = MODELS_DIR
    os.makedirs(assets_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    set_seed()
    
    # 1. Load sequence tensors and tabular data
    tensors = build_1d_signal_tensors()
    splits = load_temporal_splits(include_tactical=True)
    
    # 2. Train Bi-LSTM with Temporal Attention
    lstm_model, lstm_tr, lstm_val, lstm_te, tr_probs, val_probs, te_probs, alphas_h, alphas_a = train_bilstm_attention(
        tensors, assets_dir, models_dir
    )
    
    # 3. Plot Attention Saliency Weights
    plot_attention_saliency(alphas_h, alphas_a, assets_dir)
    
    # 4. Multi-Paradigm Stacking Ensemble
    bilstm_probs = (tr_probs, val_probs, te_probs)
    meta_clf, stack, soft, y = run_stacking_ensemble(
        splits, tensors, bilstm_probs, assets_dir, models_dir
    )

    # 5. Compile Bi-LSTM & Stacking Benchmark Table (every number computed above, none typed in)
    summary_rows = [
        {
            "Model Architecture": "Bi-LSTM + Temporal Attention",
            "Paradigm": "Gated Recurrence & Attention Saliency (Notes p. 10–12)",
            "Input Representation": "Sequential Signal Tensors (10 matches x 8 channels)",
            "Train Acc": lstm_tr["accuracy"],
            "Val Acc": lstm_val["accuracy"],
            "Test Acc": lstm_te["accuracy"],
            "Macro F1": lstm_te["macro_f1"],
            "Draw F1": lstm_te["draw_f1"],
            "Log-Loss": lstm_te["log_loss"],
            "RPS": evaluate_ranked_probability_score(y["test"], te_probs),
            "Notes": "checkpoint with the lowest validation loss"
        },
        {
            "Model Architecture": "Multi-Paradigm Stacking Meta-Ensemble",
            "Paradigm": "Meta-Learning Blend (XGBoost + 1D-CNN + Bi-LSTM)",
            "Input Representation": "Level-1 Probability Distribution Vector (9D)",
            "Train Acc": stack["train"]["accuracy"],
            "Val Acc": stack["val"]["accuracy"],
            "Test Acc": stack["test"]["accuracy"],
            "Macro F1": stack["test"]["macro_f1"],
            "Draw F1": stack["test"]["draw_f1"],
            "Log-Loss": stack["test"]["log_loss"],
            "RPS": stack["test"]["rps"],
            "Notes": "meta-model fitted on the validation season; Val Acc is 5-fold out-of-fold"
        },
        {
            "Model Architecture": "Simple Soft-Voting Average Ensemble",
            "Paradigm": "Uniform Bayesian Probability Averaging",
            "Input Representation": "Mean(P_XGB + P_CNN + P_LSTM)",
            "Train Acc": soft["train"]["accuracy"],
            "Val Acc": soft["val"]["accuracy"],
            "Test Acc": soft["test"]["accuracy"],
            "Macro F1": soft["test"]["macro_f1"],
            "Draw F1": soft["test"]["draw_f1"],
            "Log-Loss": soft["test"]["log_loss"],
            "RPS": soft["test"]["rps"],
            "Notes": "nothing fitted: equal-weight average of the three models"
        }
    ]
    
    df_summary = pd.DataFrame(summary_rows)
    print("\n" + "="*55)
    print("BI-LSTM & STACKING BENCHMARK TABLE")
    print("="*55)
    print(df_summary.to_string(index=False))
    
    # Save artifacts
    df_summary.to_csv(os.path.join(RESULTS_DIR, "lstm_stacking.csv"), index=False)
    
    # 6. Plot Master Comparison Across All Model Families
    plot_master_paradigm_comparison(assets_dir, models_dir)

if __name__ == "__main__":
    main()

