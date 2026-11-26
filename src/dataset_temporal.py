import os
import joblib
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler

from config import ROOT, FEATURES_TACTICAL, MODELS_DIR, TRAIN_END, VAL_END

def get_project_root():
    return ROOT

class FootballTemporalDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
        
    def __len__(self):
        return len(self.X)
        
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

def load_temporal_splits(include_tactical=True):
    """
    Load dataset and return strictly chronological splits:
    - Train: Date < TRAIN_END
    - Val:   TRAIN_END <= Date < VAL_END
    - Test:  Date >= VAL_END
    (TRAIN_END / VAL_END are set in config.yaml)
    The StandardScaler is fitted on Train only. Note: the static tactical features (include_tactical)
    are team profiles averaged over every match before TRAIN_END, so for TRAINING matches they contain
    the match's own result and later ones (check_leakage.py flags this); validation and test matches
    only see earlier data.
    keys_train / keys_val / keys_test give (Date, HomeTeam, AwayTeam) for every row, so predictions
    from other inputs (e.g. the sequence tensors of train_cnn_autoencoder.py) can be joined by match
    rather than by row position.
    """
    df = pd.read_csv(FEATURES_TACTICAL)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    
    target_map = {"H": 0, "D": 1, "A": 2}
    df["target_idx"] = df["target"].map(target_map)
    
    # Chronological masks
    train_mask = df["Date"] < TRAIN_END
    val_mask = (df["Date"] >= TRAIN_END) & (df["Date"] < VAL_END)
    test_mask = df["Date"] >= VAL_END
    
    # Select feature columns
    metadata_cols = ["Date", "HomeTeam", "AwayTeam", "target", "target_idx"]
    if not include_tactical:
        tactical_cols = [
            "home_pc1", "home_pc2", "away_pc1", "away_pc2",
            "home_cluster", "away_cluster", "delta_pc1", "delta_pc2", "tactical_mismatch"
        ]
        feature_cols = [c for c in df.columns if c not in metadata_cols and c not in tactical_cols]
    else:
        feature_cols = [c for c in df.columns if c not in metadata_cols]
        
    X_train_raw = df.loc[train_mask, feature_cols].values
    y_train = df.loc[train_mask, "target_idx"].values
    
    X_val_raw = df.loc[val_mask, feature_cols].values
    y_val = df.loc[val_mask, "target_idx"].values
    
    X_test_raw = df.loc[test_mask, feature_cols].values
    y_test = df.loc[test_mask, "target_idx"].values
    
    # Scale: fit ONLY on training set!
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_val = scaler.transform(X_val_raw)
    X_test = scaler.transform(X_test_raw)
    
    scaler_path = os.path.join(MODELS_DIR, "temporal_scaler.pkl")
    joblib.dump(scaler, scaler_path)
    
    def keys(mask):
        part = df.loc[mask, ["Date", "HomeTeam", "AwayTeam"]]
        return list(zip(part["Date"], part["HomeTeam"], part["AwayTeam"]))

    split_data = {
        "X_train": X_train, "y_train": y_train,
        "X_val": X_val, "y_val": y_val,
        "X_test": X_test, "y_test": y_test,
        "keys_train": keys(train_mask), "keys_val": keys(val_mask), "keys_test": keys(test_mask),
        "feature_cols": feature_cols,
        "scaler": scaler,
        "train_dates": (df.loc[train_mask, "Date"].min(), df.loc[train_mask, "Date"].max()),
        "val_dates": (df.loc[val_mask, "Date"].min(), df.loc[val_mask, "Date"].max()),
        "test_dates": (df.loc[test_mask, "Date"].min(), df.loc[test_mask, "Date"].max())
    }
    return split_data

def get_temporal_dataloaders(batch_size=32, include_tactical=True):
    splits = load_temporal_splits(include_tactical=include_tactical)
    train_dataset = FootballTemporalDataset(splits["X_train"], splits["y_train"])
    val_dataset = FootballTemporalDataset(splits["X_val"], splits["y_val"])
    test_dataset = FootballTemporalDataset(splits["X_test"], splits["y_test"])
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, test_loader, splits

if __name__ == "__main__":
    splits = load_temporal_splits()
    print("Temporal Split Verification:")
    print(f"Features count: {len(splits['feature_cols'])}")
    print(f"Features: {splits['feature_cols']}")
    print(f"Train: X={splits['X_train'].shape}, y={splits['y_train'].shape} ({splits['train_dates'][0].strftime('%Y-%m-%d')} to {splits['train_dates'][1].strftime('%Y-%m-%d')})")
    print(f"Val:   X={splits['X_val'].shape}, y={splits['y_val'].shape} ({splits['val_dates'][0].strftime('%Y-%m-%d')} to {splits['val_dates'][1].strftime('%Y-%m-%d')})")
    print(f"Test:  X={splits['X_test'].shape}, y={splits['y_test'].shape} ({splits['test_dates'][0].strftime('%Y-%m-%d')} to {splits['test_dates'][1].strftime('%Y-%m-%d')})")

