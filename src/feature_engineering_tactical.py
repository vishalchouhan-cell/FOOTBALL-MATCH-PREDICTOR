import os
import joblib
import pandas as pd
import numpy as np
from collections import defaultdict

from feature_utils import (
    LAST_N_MATCHES,
    get_team_stats,
    get_match_result,
    add_match
)
from config import ROOT, CLEAN_MATCHES, FEATURES_TACTICAL, MODELS_DIR

def get_project_root():
    return ROOT

def load_clean_data():
    df = pd.read_csv(CLEAN_MATCHES)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    return df

def load_tactical_profiles():
    profile_path = os.path.join(MODELS_DIR, "tactical_profiles.csv")
    if not os.path.exists(profile_path):
        from tactical_profiler import load_all_raw_matches, extract_team_tactical_profiles, build_pca_and_kmeans
        raw_df = load_all_raw_matches()
        profiles = extract_team_tactical_profiles(raw_df)
        build_pca_and_kmeans(profiles)
        
    profiles = pd.read_csv(profile_path).set_index("Team")
    return (profiles,) + promoted_team_fallback(profiles)


def promoted_team_fallback(profiles):
    """PCA coordinates and cluster for teams with no profile (promoted after the cut-off date):
    the centre of the Low-Block / Relegation-Battle archetype, i.e. the cluster with the LOWEST mean
    PC1 (tactical_profiler.py names the archetypes by PC1 in the same way). K-Means numbers its
    clusters arbitrarily, so the cluster is found from the data, not assumed to be number 2."""
    low_block = int(profiles.groupby("Cluster")["PC1"].mean().idxmin())
    members = profiles[profiles["Cluster"] == low_block]
    return members["PC1"].mean(), members["PC2"].mean(), low_block

def create_enriched_features(df, profiles, fallback_pc1, fallback_pc2, fallback_cluster):
    team_history = defaultdict(list)
    feature_rows = []

    for _, row in df.iterrows():
        home = row["HomeTeam"]
        away = row["AwayTeam"]

        # Ensure warm-up history of LAST_N_MATCHES matches per team (config.yaml: form_window)
        if len(team_history[home]) < LAST_N_MATCHES or len(team_history[away]) < LAST_N_MATCHES:
            home_result, away_result = get_match_result(row)
            add_match(team_history[home], home_result, row["FTHG"], row["FTAG"], row["HS"], True)
            add_match(team_history[away], away_result, row["FTAG"], row["FTHG"], row["AS"], False)
            continue

        home_stats = get_team_stats(team_history[home])
        away_stats = get_team_stats(team_history[away])

        # Get Tactical PCA coordinates & Archetype clusters
        if home in profiles.index:
            home_pc1 = profiles.loc[home, "PC1"]
            home_pc2 = profiles.loc[home, "PC2"]
            home_cluster = int(profiles.loc[home, "Cluster"])
        else:
            home_pc1 = fallback_pc1
            home_pc2 = fallback_pc2
            home_cluster = fallback_cluster

        if away in profiles.index:
            away_pc1 = profiles.loc[away, "PC1"]
            away_pc2 = profiles.loc[away, "PC2"]
            away_cluster = int(profiles.loc[away, "Cluster"])
        else:
            away_pc1 = fallback_pc1
            away_pc2 = fallback_pc2
            away_cluster = fallback_cluster

        # Compute Tactical Mismatches
        delta_pc1 = home_pc1 - away_pc1
        delta_pc2 = home_pc2 - away_pc2
        tactical_mismatch = np.sqrt(delta_pc1**2 + delta_pc2**2)

        feature_rows.append({
            "Date": row["Date"],
            "HomeTeam": home,
            "AwayTeam": away,

            # Standard rolling statistics
            "home_win_rate": home_stats["win_rate"],
            "away_win_rate": away_stats["win_rate"],
            "home_avg_goals": home_stats["avg_goals"],
            "away_avg_goals": away_stats["avg_goals"],
            "home_last5_points": home_stats["last5_points"],
            "away_last5_points": away_stats["last5_points"],
            "home_form": home_stats["home_form"],
            "away_form": away_stats["away_form"],
            "home_goal_difference": home_stats["goal_difference"],
            "away_goal_difference": away_stats["goal_difference"],
            "home_avg_conceded": home_stats["avg_conceded"],
            "away_avg_conceded": away_stats["avg_conceded"],
            "home_avg_shots": home_stats["avg_shots"],
            "away_avg_shots": away_stats["avg_shots"],
            "home_streak": home_stats["streak"],
            "away_streak": away_stats["streak"],

            # Unsupervised Tactical & PCA Mismatch features
            "home_pc1": home_pc1,
            "home_pc2": home_pc2,
            "away_pc1": away_pc1,
            "away_pc2": away_pc2,
            "home_cluster": home_cluster,
            "away_cluster": away_cluster,
            "delta_pc1": delta_pc1,
            "delta_pc2": delta_pc2,
            "tactical_mismatch": tactical_mismatch,

            "target": row["FTR"]
        })

        home_result, away_result = get_match_result(row)
        add_match(team_history[home], home_result, row["FTHG"], row["FTAG"], row["HS"], True)
        add_match(team_history[away], away_result, row["FTAG"], row["FTHG"], row["AS"], False)

    return pd.DataFrame(feature_rows)

def main():
    df = load_clean_data()
    profiles, fb_pc1, fb_pc2, fb_cluster = load_tactical_profiles()
    
    features_df = create_enriched_features(df, profiles, fb_pc1, fb_pc2, fb_cluster)
    
    output_path = FEATURES_TACTICAL
    features_df.to_csv(output_path, index=False)
    print(f"Saved enriched feature dataset to {output_path} (Shape: {features_df.shape})")

    # Quick statistics
    print("\nTactical mismatch summary by target class:")
    print(features_df.groupby("target")[["delta_pc1", "delta_pc2", "tactical_mismatch"]].mean().round(3))

if __name__ == "__main__":
    main()

