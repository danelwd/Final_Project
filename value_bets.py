\
import argparse, json, math
import pandas as pd
from pathlib import Path
import joblib
from tabulate import tabulate

ART = Path("artifacts")

def implied_prob_from_decimal_odds(odds: float) -> float:
    if odds is None or odds <= 1.0:
        return float("nan")
    return 1.0 / odds

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute value bets using model vs bookmaker odds (decimal).")
    parser.add_argument("--odds_csv", required=False, help="CSV with columns: home_team, away_team, season, odds_home (decimal)")
    parser.add_argument("--home_team", help="Single match mode: home team")
    parser.add_argument("--away_team", help="Single match mode: away team")
    parser.add_argument("--season", default="2024/2025")
    parser.add_argument("--odds_home", type=float, help="Decimal odds for home win")
    parser.add_argument("--out_csv", default=str(ART / "value_bets.csv"))
    args = parser.parse_args()

    model_path = ART / "model.joblib"
    if not model_path.exists():
        raise SystemExit("Model not found. Train first: python src/train.py")
    pipe = joblib.load(model_path)

    # Load the training data to get the mean values for missing strength features
    CLEAN = Path("data/clean")
    strength_file = CLEAN / "matches_with_strength.parquet"
    if strength_file.exists():
        df_train = pd.read_parquet(strength_file)
        home_strength_mean = df_train["home_strength"].mean() if "home_strength" in df_train.columns else 0.0
        away_strength_mean = df_train["away_strength"].mean() if "away_strength" in df_train.columns else 0.0
        strength_ratio_mean = df_train["strength_ratio"].mean() if "strength_ratio" in df_train.columns else 1.0
        home_strength_avg_mean = df_train["home_strength_avg"].mean() if "home_strength_avg" in df_train.columns else 0.0
        away_strength_avg_mean = df_train["away_strength_avg"].mean() if "away_strength_avg" in df_train.columns else 0.0
        strength_ratio_avg_mean = df_train["strength_ratio_avg"].mean() if "strength_ratio_avg" in df_train.columns else 1.0
    else:
        home_strength_mean = 0.0
        away_strength_mean = 0.0
        strength_ratio_mean = 1.0
        home_strength_avg_mean = 0.0
        away_strength_avg_mean = 0.0
        strength_ratio_avg_mean = 1.0

    rows = []
    if args.odds_csv:
        df = pd.read_csv(args.odds_csv)
        for _, r in df.iterrows():
            # Use provided values or fall back to means
            home_strength = r.get("home_strength") if pd.notna(r.get("home_strength")) else home_strength_mean
            away_strength = r.get("away_strength") if pd.notna(r.get("away_strength")) else away_strength_mean
            strength_ratio = r.get("strength_ratio") if pd.notna(r.get("strength_ratio")) else strength_ratio_mean
            home_strength_avg = r.get("home_strength_avg") if pd.notna(r.get("home_strength_avg")) else home_strength_avg_mean
            away_strength_avg = r.get("away_strength_avg") if pd.notna(r.get("away_strength_avg")) else away_strength_avg_mean
            strength_ratio_avg = r.get("strength_ratio_avg") if pd.notna(r.get("strength_ratio_avg")) else strength_ratio_avg_mean
            
            X = pd.DataFrame({
                "home_team":[r["home_team"]],
                "away_team":[r["away_team"]],
                "season":[r.get("season","2024/2025")],
                "home_strength":[home_strength],
                "away_strength":[away_strength],
                "strength_ratio":[strength_ratio],
                "home_strength_avg":[home_strength_avg],
                "away_strength_avg":[away_strength_avg],
                "strength_ratio_avg":[strength_ratio_avg]
            })
            p = float(pipe.predict_proba(X)[:,1][0])
            p_implied = implied_prob_from_decimal_odds(float(r["odds_home"]))
            edge = p - p_implied if not math.isnan(p_implied) else float("nan")
            rows.append({
                "home_team": r["home_team"],
                "away_team": r["away_team"],
                "season": r.get("season","2024/2025"),
                "odds_home": r["odds_home"],
                "p_model": round(p, 4),
                "p_implied": round(p_implied, 4) if not math.isnan(p_implied) else None,
                "edge": round(edge, 4) if not math.isnan(edge) else None
            })
    else:
        if not (args.home_team and args.away_team and args.odds_home):
            raise SystemExit("Provide either --odds_csv or single-match args: --home_team --away_team --odds_home [--season]")
        X = pd.DataFrame({
            "home_team":[args.home_team],
            "away_team":[args.away_team],
            "season":[args.season],
            "home_strength":[home_strength_mean],
            "away_strength":[away_strength_mean],
            "strength_ratio":[strength_ratio_mean],
            "home_strength_avg":[home_strength_avg_mean],
            "away_strength_avg":[away_strength_avg_mean],
            "strength_ratio_avg":[strength_ratio_avg_mean]
        })
        p = float(pipe.predict_proba(X)[:,1][0])
        p_implied = implied_prob_from_decimal_odds(args.odds_home)
        edge = p - p_implied if not math.isnan(p_implied) else float("nan")
        rows.append({
            "home_team": args.home_team,
            "away_team": args.away_team,
            "season": args.season,
            "odds_home": args.odds_home,
            "p_model": round(p, 4),
            "p_implied": round(p_implied, 4) if not math.isnan(p_implied) else None,
            "edge": round(edge, 4) if not math.isnan(edge) else None
        })

    out_df = pd.DataFrame(rows)
    ART.mkdir(exist_ok=True)
    out_path = Path(args.out_csv)
    out_df.to_csv(out_path, index=False)
    print(tabulate(out_df, headers="keys", tablefmt="github"))
    print(f"\n[values] wrote {out_path}")
