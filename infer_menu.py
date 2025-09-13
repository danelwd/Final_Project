#!/usr/bin/env python
import sys, json, csv
import joblib
import pandas as pd
from pathlib import Path
from datetime import datetime

ART = Path("artifacts")
CLEAN = Path("data/clean")

def load_df():
    p = CLEAN / "matches_with_strength.parquet"
    if p.exists():
        return pd.read_parquet(p)
    p = CLEAN / "matches.parquet"
    if p.exists():
        return pd.read_parquet(p)
    raise SystemExit("No clean dataset found. Run: python src/ingest.py [and src/features.py]")

def unique_sorted(series):
    return sorted(set([str(x).strip() for x in series.dropna().unique() if str(x).strip()]))

def choose_from_list(options, title="Choose:", page=30):
    while True:
        print(f"\n{title} (total {len(options)})")
        q = input("Type part of the name to filter (or ENTER to show first page): ").strip().lower()
        filtered = [o for o in options if q in o.lower()] if q else options
        if not filtered:
            print("No matches. Try again.")
            continue
        for i, name in enumerate(filtered[:page], 1):
            print(f"{i:>2}. {name}")
        sel = input("Enter number (1..{n}) or 's' to search again: ".format(n=min(len(filtered), page))).strip()
        if sel.lower() == 's' or not sel:
            continue
        if not sel.isdigit():
            print("Please enter a number.")
            continue
        idx = int(sel)
        if 1 <= idx <= min(len(filtered), page):
            return filtered[idx-1]

def log_result(row: dict):
    ART.mkdir(exist_ok=True)
    out_path = ART / "infer_results.csv"
    write_header = not out_path.exists()
    with out_path.open("a", newline='', encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if write_header:
            writer.writeheader()
        writer.writerow(row)

def main():
    model_path = ART / "model.joblib"
    if not model_path.exists():
        raise SystemExit("Model not found. Train first: python src/train.py")

    df = load_df()
    if not {"home_team","away_team"}.issubset(df.columns):
        raise SystemExit("Dataset missing team columns. Re-run ingest.")

    teams = unique_sorted(pd.concat([df["home_team"], df["away_team"]], ignore_index=True))

    home = choose_from_list(teams, title="Select HOME team")
    away_candidates = [t for t in teams if t != home]
    away = choose_from_list(away_candidates, title="Select AWAY team")

    season = None
    if "season" in df.columns:
        mode_season = df["season"].dropna().astype(str).mode()
        season_default = mode_season.iloc[0] if not mode_season.empty else "2024/2025"
        val = input(f"Season [{season_default}]: ").strip()
        season = val or season_default
    else:
        season = "2024/2025"

    hs = df["home_strength"].mean() if "home_strength" in df.columns else None
    as_ = df["away_strength"].mean() if "away_strength" in df.columns else None
    def ask_float(prompt, default):
        s = input(f"{prompt} [{'' if default is None else round(default,2)}]: ").strip()
        if not s:
            return default
        try:
            return float(s)
        except:
            print("Invalid number, using default.")
            return default

    home_strength = ask_float("Home strength (optional)", hs)
    away_strength = ask_float("Away strength (optional)", as_)

    pipe = joblib.load(model_path)
    X = pd.DataFrame({
        "home_team":[home],
        "away_team":[away],
        "season":[season],
        "home_strength":[home_strength],
        "away_strength":[away_strength],
    })
    proba = float(pipe.predict_proba(X)[:,1][0])

    print("\n====================================")
    print(f"HOME: {home} | AWAY: {away} | Season: {season}")
    print(f"P(home win) = {proba:.3f}")
    print("====================================\n")

    row = {
        "timestamp": datetime.utcnow().isoformat(),
        "home_team": home,
        "away_team": away,
        "season": season,
        "home_strength": home_strength,
        "away_strength": away_strength,
        "p_home_win": round(proba,4),
    }
    log_result(row)
    print(f"Saved to {ART/'infer_results.csv'}")

if __name__ == "__main__":
    main()
