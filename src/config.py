"""Project settings, loaded once from config.yaml at the project root.

Every script imports paths and constants from here instead of hard-coding them,
so the pipeline runs from any working directory, and a new league, season range
or split date only needs a change in config.yaml.
"""
import os
import random

import numpy as np
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CONFIG_PATH = os.path.join(ROOT, "config.yaml")

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    CFG = yaml.safe_load(f)


def _abs(rel_path):
    """Turn a path from config.yaml (relative to the project root) into an absolute path."""
    return os.path.join(ROOT, *rel_path.split("/"))


# League
LEAGUE_CODE = CFG["league"]["code"]
LEAGUE_NAME = CFG["league"]["name"]

# Folders
RAW_DIR = _abs(CFG["paths"]["raw_dir"])
PROCESSED_DIR = _abs(CFG["paths"]["processed_dir"])
MODELS_DIR = _abs(CFG["paths"]["models_dir"])
RESULTS_DIR = _abs(CFG["paths"]["results_dir"])
ASSETS_DIR = _abs(CFG["paths"]["assets_dir"])

# Raw season files for the configured league only, e.g. data/raw/E0_*.csv
RAW_GLOB = os.path.join(RAW_DIR, f"{LEAGUE_CODE}_*.csv")

# Data files
CLEAN_MATCHES = _abs(CFG["files"]["clean_matches"])
FEATURES_TACTICAL = _abs(CFG["files"]["features_tactical"])

# Chronological split boundaries (strings like "2023-07-01")
TRAIN_END = str(CFG["split"]["train_end"])
VAL_END = str(CFG["split"]["val_end"])

# Feature settings
FORM_WINDOW = int(CFG["features"]["form_window"])
SEQUENCE_LENGTH = int(CFG["features"]["sequence_length"])

SEED = int(CFG["seed"])


def set_seed(seed=SEED):
    """Seed Python, NumPy and (if installed) PyTorch so training runs are repeatable."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass
