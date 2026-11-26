import os
os.environ['LOKY_MAX_CPU_COUNT'] = '4'

import glob
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

from config import ROOT, RAW_GLOB, MODELS_DIR, ASSETS_DIR, TRAIN_END

def get_project_root():
    """Get the absolute path to the project root directory."""
    return ROOT

def load_all_raw_matches(raw_dir=None):
    """Load and chronologically sort all raw match data (league set in config.yaml)."""
    pattern = RAW_GLOB if raw_dir is None else os.path.join(raw_dir, "*.csv")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No raw match files found matching {pattern}")
    dfs = [pd.read_csv(f) for f in files]
    df = pd.concat(dfs, ignore_index=True)
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
    df = df.sort_values("Date").reset_index(drop=True)
    return df

def extract_team_tactical_profiles(df, end_date=TRAIN_END):
    """
    Extract multi-dimensional tactical metrics strictly from training period (Date < end_date).
    This keeps validation and test matches (on or after end_date) free of leakage, but it does NOT
    for training matches: each profile averages ALL of a team's matches before end_date, so a
    training match's tactical features include its own result and later results (goal difference,
    conversion rate, ...). check_leakage.py flags this as a known leak; the walk-forward evaluation
    therefore uses the rolling style vectors of style_vectors.py instead.
    """
    train_df = df[df["Date"] < end_date].copy()
    teams = sorted(train_df["HomeTeam"].unique())
    
    records = []
    for team in teams:
        home_m = train_df[train_df["HomeTeam"] == team]
        away_m = train_df[train_df["AwayTeam"] == team]
        n_matches = len(home_m) + len(away_m)
        
        gf = home_m["FTHG"].sum() + away_m["FTAG"].sum()
        ga = home_m["FTAG"].sum() + away_m["FTHG"].sum()
        shots = home_m["HS"].sum() + away_m["AS"].sum()
        sot = home_m["HST"].sum() + away_m["AST"].sum()
        corners = home_m["HC"].sum() + away_m["AC"].sum()
        fouls = home_m["HF"].sum() + away_m["AF"].sum()
        yc = home_m["HY"].sum() + away_m["AY"].sum()
        rc = home_m["HR"].sum() + away_m["AR"].sum()
        sot_conc = home_m["AST"].sum() + away_m["HST"].sum()
        
        records.append({
            "Team": team,
            "Matches": n_matches,
            "conversion_rate": gf / max(sot, 1),
            "shot_accuracy": sot / max(shots, 1),
            "shots_per_corner": shots / max(corners, 1),
            "defensive_solidity": ga / max(sot_conc, 1),
            "fouls_per_game": fouls / n_matches,
            "card_index": (yc + 3 * rc) / n_matches,
            "shots_per_game": shots / n_matches,
            "goal_diff_per_game": (gf - ga) / n_matches
        })
        
    profile_df = pd.DataFrame(records).set_index("Team")
    return profile_df

def build_pca_and_kmeans(profile_df, assets_dir=None, models_dir=None):
    """
    Fit StandardScaler, PCA(2 components) and KMeans(3 clusters) on training profiles.
    Generates Scree Plot and PCA Cluster Scatter Plot.
    """
    if assets_dir is None:
        assets_dir = ASSETS_DIR
    if models_dir is None:
        models_dir = MODELS_DIR
        
    os.makedirs(assets_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)
    
    feature_cols = [c for c in profile_df.columns if c != "Matches"]
    X = profile_df[feature_cols].values
    
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 1. Full PCA for Scree Plot
    full_pca = PCA()
    full_pca.fit(X_scaled)
    evr = full_pca.explained_variance_ratio_
    cum_evr = np.cumsum(evr)
    
    # Generate Scree Plot
    plt.figure(figsize=(9, 5))
    x_ticks = np.arange(1, len(evr) + 1)
    plt.bar(x_ticks, evr * 100, alpha=0.7, color="#2b5c8f", label="Individual Variance (%)")
    plt.plot(x_ticks, cum_evr * 100, color="#d9534f", marker="o", linewidth=2.5, label="Cumulative Variance (%)")
    for i, (v, c) in enumerate(zip(evr, cum_evr)):
        plt.text(i + 1, v * 100 + 1, f"{v*100:.1f}%", ha="center", fontsize=9, fontweight="bold")
    plt.xlabel("Principal Component", fontsize=11, fontweight="bold")
    plt.ylabel("Variance Explained (%)", fontsize=11, fontweight="bold")
    plt.title("Scree Plot: Team Tactical Profiling PCA", fontsize=13, fontweight="bold")
    plt.xticks(x_ticks, [f"PC{i}" for i in x_ticks])
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(frameon=True)
    plt.tight_layout()
    scree_path = os.path.join(assets_dir, "tactical_scree_plot.png")
    plt.savefig(scree_path, dpi=200)
    plt.close()
    print(f"Saved Scree plot to {scree_path}")
    
    # 2. 2-Component PCA for Dimensionality Reduction & Visualization
    pca_2 = PCA(n_components=2)
    X_pca = pca_2.fit_transform(X_scaled)
    
    # 3. K-Means Clustering (k=3)
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_pca)
    
    profile_df["PC1"] = X_pca[:, 0]
    profile_df["PC2"] = X_pca[:, 1]
    profile_df["Cluster"] = clusters
    
    # Cluster labels & color palette
    cluster_names = {
        0: "Archetype 0: Transition / Mid-Table",
        1: "Archetype 1: Elite Dominant Attack",
        2: "Archetype 2: Low-Block / Relegation Battle"
    }
    # Dynamically match cluster labels to domain meaning based on mean PC1
    cluster_means = profile_df.groupby("Cluster")["PC1"].mean()
    sorted_clusters = cluster_means.sort_values(ascending=False).index.tolist()
    # High PC1 = Elite, Middle = Transition, Low = Low-Block
    cluster_map = {
        sorted_clusters[0]: "Elite Dominant Attack",
        sorted_clusters[1]: "High-Tempo / Transition",
        sorted_clusters[2]: "Low-Block / Defensive Resistance"
    }
    profile_df["Archetype"] = profile_df["Cluster"].map(cluster_map)
    
    colors = {
        sorted_clusters[0]: "#2ca02c",  # Green
        sorted_clusters[1]: "#1f77b4",  # Blue
        sorted_clusters[2]: "#d62728"   # Red
    }
    
    # Generate PCA Cluster Scatter Plot
    plt.figure(figsize=(11, 7))
    for c_id in range(3):
        sub = profile_df[profile_df["Cluster"] == c_id]
        plt.scatter(
            sub["PC1"], sub["PC2"],
            s=120, color=colors[c_id],
            label=f"{cluster_map[c_id]} (n={len(sub)})",
            edgecolors="black", linewidth=1.2, alpha=0.85
        )
        for team, row in sub.iterrows():
            plt.annotate(
                team, (row["PC1"], row["PC2"]),
                xytext=(5, 4), textcoords="offset points",
                fontsize=8.5, fontweight="medium"
            )
            
    plt.axhline(0, color="gray", linestyle="--", alpha=0.4)
    plt.axvline(0, color="gray", linestyle="--", alpha=0.4)
    plt.xlabel(f"PC1 ({pca_2.explained_variance_ratio_[0]*100:.1f}% Variance): Attacking Dominance & Conversion", fontsize=11, fontweight="bold")
    plt.ylabel(f"PC2 ({pca_2.explained_variance_ratio_[1]*100:.1f}% Variance): Physical Aggression & Foul Rate", fontsize=11, fontweight="bold")
    plt.title("Unsupervised Team Tactical Archetypes (PCA + K-Means)", fontsize=13, fontweight="bold")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(frameon=True, loc="upper right")
    plt.tight_layout()
    cluster_path = os.path.join(assets_dir, "tactical_clusters_2d.png")
    plt.savefig(cluster_path, dpi=200)
    plt.close()
    print(f"Saved PCA Clusters plot to {cluster_path}")
    
    # Save artifacts
    joblib.dump(scaler, os.path.join(models_dir, "tactical_scaler.pkl"))
    joblib.dump(pca_2, os.path.join(models_dir, "tactical_pca.pkl"))
    joblib.dump(kmeans, os.path.join(models_dir, "tactical_kmeans.pkl"))
    profile_df.to_csv(os.path.join(models_dir, "tactical_profiles.csv"))
    print(f"Saved tactical models and profile CSV to {models_dir}")
    
    return profile_df, scaler, pca_2, kmeans, cluster_map

if __name__ == "__main__":
    df = load_all_raw_matches()
    profiles = extract_team_tactical_profiles(df)
    build_pca_and_kmeans(profiles)
