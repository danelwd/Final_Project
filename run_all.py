#!/usr/bin/env python
import subprocess, sys, argparse, shlex

STEPS = [
    ("Ingest", "python src/ingest.py"),
    ("EDA", "python src/eda.py"),
    ("Features", "python src/features.py"),
    ("Train", "python src/train.py"),
]

def run(cmd):
    print(f"\n=== Running: {cmd} ===")
    res = subprocess.run(shlex.split(cmd))
    if res.returncode != 0:
        sys.exit(res.returncode)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the full FC25 Betting Advisor pipeline.")
    parser.add_argument("--no-eda", action="store_true", help="Skip EDA step")
    parser.add_argument("--no-features", action="store_true", help="Skip feature engineering")
    parser.add_argument("--only", choices=["ingest","eda","features","train","infer","value"], help="Run only a single step")
    parser.add_argument("--infer", nargs=3, metavar=("HOME","AWAY","SEASON"), help="Run inference after training")
    parser.add_argument("--value", nargs="+", metavar=("ARGS"), help="Run value bets with args (e.g., --home_team A --away_team B --odds_home 2.1)")
    parser.add_argument("--menu", action="store_true", help="Run interactive infer menu after training")
    args = parser.parse_args()

    if args.only:
        if args.only == "ingest":
            run("python src/ingest.py")
        elif args.only == "eda":
            run("python src/eda.py")
        elif args.only == "features":
            run("python src/features.py")
        elif args.only == "train":
            run("python src/train.py")
        elif args.only == "infer":
            if not args.infer:
                print("Usage: --only infer --infer HOME AWAY SEASON")
                sys.exit(2)
            home, away, season = args.infer
            run(f'python src/infer.py --home_team "{home}" --away_team "{away}" --season "{season}"')
        elif args.only == "value":
            if not args.value:
                print("Usage: --only value --value [args...]  (same args as src/value_bets.py)")
                sys.exit(2)
            run("python src/value_bets.py " + " ".join(args.value))
        sys.exit(0)

    # Full pipeline
    run("python src/ingest.py")
    if not args.no_eda:
        run("python src/eda.py")
    if not args.no_features:
        run("python src/features.py")
    run("python src/train.py")

    if args.infer:
        home, away, season = args.infer
        run(f'python src/infer.py --home_team "{home}" --away_team "{away}" --season "{season}"')
    if args.menu:
        run("python src/infer_menu.py")
    if args.value:
        run("python src/value_bets.py " + " ".join(args.value))
