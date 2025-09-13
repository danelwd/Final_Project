\
import argparse
import joblib
import pandas as pd
from pathlib import Path

ART = Path("artifacts")

parser = argparse.ArgumentParser()
parser.add_argument("--home_team", required=True)
parser.add_argument("--away_team", required=True)
parser.add_argument("--season", default="2024/2025")
parser.add_argument("--home_strength", type=float, default=None)
parser.add_argument("--away_strength", type=float, default=None)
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
else:
    home_strength_mean = 0.0
    away_strength_mean = 0.0

# Use provided values or fall back to means
home_strength = args.home_strength if args.home_strength is not None else home_strength_mean
away_strength = args.away_strength if args.away_strength is not None else away_strength_mean

X = pd.DataFrame({
    "home_team":[args.home_team],
    "away_team":[args.away_team],
    "season":[args.season],
    "home_strength":[home_strength],
    "away_strength":[away_strength],
})
proba = pipe.predict_proba(X)[:,1][0]
print(f"P(home win) = {proba:.3f}")
