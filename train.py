\
from pathlib import Path
import json
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.ensemble import GradientBoostingClassifier
import joblib

CLEAN = Path("data/clean")
ART = Path("artifacts")
ART.mkdir(exist_ok=True)

def load_df() -> pd.DataFrame:
    p = CLEAN / "matches_with_strength.parquet"
    if not p.exists():
        p = CLEAN / "matches.parquet"
    if not p.exists():
        raise SystemExit("No matches parquet found. Run ingest/features first.")
    df = pd.read_parquet(p)
    # Ensure required fields
    needed = ["home_team","away_team","home_win"]
    for col in needed:
        if col not in df.columns:
            raise SystemExit(f"Required column missing: {col}")
    # Optional numeric features
    for col in ["home_strength","away_strength","strength_ratio","home_strength_avg","away_strength_avg","strength_ratio_avg"]:
        if col not in df.columns:
            df[col] = None
    # Season as str if present
    if "season" in df.columns:
        df["season"] = df["season"].astype(str)
    return df

def make_xy(df: pd.DataFrame):
    X = pd.DataFrame({
        "home_team": df["home_team"].astype(str),
        "away_team": df["away_team"].astype(str),
        "season": df["season"].astype(str) if "season" in df.columns else "unknown",
        "home_strength": pd.to_numeric(df.get("home_strength"), errors="coerce"),
        "away_strength": pd.to_numeric(df.get("away_strength"), errors="coerce"),
        "strength_ratio": pd.to_numeric(df.get("strength_ratio"), errors="coerce"),
        "home_strength_avg": pd.to_numeric(df.get("home_strength_avg"), errors="coerce"),
        "away_strength_avg": pd.to_numeric(df.get("away_strength_avg"), errors="coerce"),
        "strength_ratio_avg": pd.to_numeric(df.get("strength_ratio_avg"), errors="coerce"),
    })
    y = df["home_win"].astype(int)
    return X, y

if __name__ == "__main__":
    df = load_df().dropna(subset=["home_team","away_team","home_win"])
    X, y = make_xy(df)

    cat_cols = ["home_team","away_team","season"]
    num_cols = ["home_strength","away_strength","strength_ratio","home_strength_avg","away_strength_avg","strength_ratio_avg"]

    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=True), cat_cols),
        ("num", StandardScaler(with_mean=False), num_cols),
    ], remainder="drop")

    clf = GradientBoostingClassifier(random_state=42)
    pipe = Pipeline([("pre", pre), ("clf", clf)])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    pipe.fit(X_train, y_train)

    proba = pipe.predict_proba(X_test)[:,1]
    auc = roc_auc_score(y_test, proba)
    report = classification_report(y_test, pipe.predict(X_test), output_dict=True)

    joblib.dump(pipe, ART / "model.joblib")
    with open(ART / "metrics.json", "w") as f:
        json.dump({"roc_auc": float(auc), "report": report, "n_train": int(len(X_train)), "n_test": int(len(X_test))}, f, indent=2)

    print(f"[train] AUC={auc:.3f}. Saved artifacts/model.joblib and artifacts/metrics.json")
