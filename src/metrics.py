"""Probabilistic scoring rules for 3-way match forecasts (columns: home, draw, away).

All per-match functions return one loss per match, so means and bootstrap
confidence intervals can be computed from the same arrays.
Lower is better for every metric except accuracy.
"""
import numpy as np

EPS = 1e-15


def _one_hot(y, k=3):
    return np.eye(k)[np.asarray(y, dtype=int)]


def rps_per_match(y, p):
    """Ranked Probability Score for ordered outcomes home > draw > away.
    RPS = 1/(K-1) * sum_k (CDF_pred_k - CDF_obs_k)^2. 0 is perfect; uniform guessing ~0.22-0.28."""
    cdf_p = np.cumsum(p, axis=1)[:, :-1]
    cdf_o = np.cumsum(_one_hot(y), axis=1)[:, :-1]
    return np.sum((cdf_p - cdf_o) ** 2, axis=1) / (p.shape[1] - 1)


def log_loss_per_match(y, p):
    p = np.clip(p, EPS, 1.0)
    return -np.log(p[np.arange(len(y)), np.asarray(y, dtype=int)])


def brier_per_match(y, p):
    """Multi-class Brier score: sum over outcomes of (p - o)^2. Range 0..2."""
    return np.sum((p - _one_hot(y)) ** 2, axis=1)


def classwise_ece(y, p, n_bins=10):
    """Expected calibration error averaged over the three outcomes.
    For each outcome, forecasts are grouped into equal-width probability bins and the
    gap between mean forecast and observed frequency is averaged, weighted by bin size."""
    y1 = _one_hot(y)
    eces = []
    edges = np.linspace(0, 1, n_bins + 1)
    for k in range(p.shape[1]):
        bins = np.clip(np.digitize(p[:, k], edges[1:-1]), 0, n_bins - 1)
        ece = 0.0
        for b in range(n_bins):
            m = bins == b
            if m.any():
                ece += m.mean() * abs(p[m, k].mean() - y1[m, k].mean())
        eces.append(ece)
    return float(np.mean(eces))


def reliability_curve(y, p, outcome, n_bins=10, min_count=15):
    """Mean forecast vs observed frequency per bin, for one outcome (0=home, 1=draw, 2=away)."""
    y1 = _one_hot(y)[:, outcome]
    edges = np.linspace(0, 1, n_bins + 1)
    bins = np.clip(np.digitize(p[:, outcome], edges[1:-1]), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = bins == b
        if m.sum() >= min_count:
            rows.append((p[m, outcome].mean(), y1[m].mean(), int(m.sum())))
    return np.array(rows)


def summarise(y, p):
    """All headline metrics for one predictor."""
    p = np.asarray(p, dtype=float)
    return {
        "n": len(y),
        "rps": float(rps_per_match(y, p).mean()),
        "log_loss": float(log_loss_per_match(y, p).mean()),
        "brier": float(brier_per_match(y, p).mean()),
        "accuracy": float((p.argmax(axis=1) == np.asarray(y)).mean()),
        "ece": classwise_ece(y, p),
        "draw_share_predicted": float((p.argmax(axis=1) == 1).mean()),
    }


def bootstrap_ci(per_match, n_boot=2000, seed=0, alpha=0.05):
    """Percentile bootstrap CI of the mean, resampling matches with replacement."""
    rng = np.random.default_rng(seed)
    per_match = np.asarray(per_match)
    idx = rng.integers(0, len(per_match), size=(n_boot, len(per_match)))
    means = per_match[idx].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))
