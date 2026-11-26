"""Downloads per-player, per-match Fantasy Premier League data (minutes, goals, assists,
expected goals/assists) from the public vaastav/Fantasy-Premier-League GitHub repository.
It is used to weight each absent player by how much he actually played and contributed
in his team's recent matches (absence_impact.py).

Run:    python src/collect_players.py
Output: data/raw/fpl/<season>/merged_gw.csv, players_raw.csv, teams.csv
Seasons already on disk are skipped; delete a season folder to download it again.
"""
import io
import os
import sys

import pandas as pd
import requests

from config import CFG, ROOT

P_CFG = CFG["players"]
FPL_DIR = os.path.join(ROOT, *P_CFG["raw_dir"].split("/"))
FILES = {"merged_gw.csv": "gws/merged_gw.csv", "players_raw.csv": "players_raw.csv", "teams.csv": "teams.csv"}


def download(url):
    r = requests.get(url, timeout=120)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    for enc in ("utf-8", "latin-1"):
        try:
            return r.content.decode(enc)
        except UnicodeDecodeError:
            continue
    return r.content.decode("utf-8", errors="replace")


def main():
    ok = True
    for season in P_CFG["seasons"]:
        folder = os.path.join(FPL_DIR, season)
        os.makedirs(folder, exist_ok=True)
        for name, rel in FILES.items():
            path = os.path.join(folder, name)
            if os.path.exists(path):
                continue
            text = download(f"{P_CFG['source']}/{season}/{rel}")
            if text is None:
                print(f"  {season}: {rel} not found in the repository")
                ok = ok and name != "merged_gw.csv"
                continue
            with open(path, "w", encoding="utf-8", newline="") as f:
                f.write(text)
        gw_path = os.path.join(folder, "merged_gw.csv")
        if os.path.exists(gw_path):
            gw = pd.read_csv(gw_path, low_memory=False)
            rnd = "round" if "round" in gw.columns else "GW"
            kick = pd.to_datetime(gw["kickoff_time"], utc=True, errors="coerce")
            extra = [c for c in ("expected_goals", "expected_assists", "starts") if c in gw.columns]
            print(f"  {season}: {len(gw):6d} player-match rows, gameweeks {gw[rnd].min()}-{gw[rnd].max()}, "
                  f"last kickoff {kick.max():%Y-%m-%d}, players {gw['name'].nunique()}, extra columns: {extra}")
    print("Done." if ok else "Done, but some seasons have no per-match file (see above).")


if __name__ == "__main__":
    main()
