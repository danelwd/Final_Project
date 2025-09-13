
from pathlib import Path
import pandas as pd

RAW = Path("data/raw")
CLEAN = Path("data/clean")
CLEAN.mkdir(parents=True, exist_ok=True)

def find_csvs(base: Path, keywords: list[str]) -> list[Path]:
    out = []
    for p in base.rglob("*.csv"):
        name = p.name.lower()
        if any(k in name for k in keywords):
            out.append(p)
    return out

def ingest_matches():
    # Look in both vendor directories for matches
    vendor_dirs = [RAW / "vendor_matches", RAW / "vendor_fc25_players"]
    candidates = []
    for vendor_dir in vendor_dirs:
        if vendor_dir.exists():
            candidates.extend(list(vendor_dir.rglob("*.csv")))
    
    if not candidates:
        print("[ingest] No match CSVs found under data/raw/vendor_matches or data/raw/vendor_fc25_players")
        return None
    # Filter for files that look like matches (not players)
    match_candidates = []
    for p in candidates:
        name_lower = p.name.lower()
        # Skip files that are clearly player files
        if any(keyword in name_lower for keyword in ["player", "fc25", "sofifa"]):
            continue
        # Prefer files with "match" in name
        if "match" in name_lower:
            match_candidates.insert(0, p)  # Put at front
        else:
            match_candidates.append(p)
    
    if not match_candidates:
        print("[ingest] No suitable match files found (all CSVs appear to be player data)")
        return None
    
    # Use the first match candidate (prefer files with "match" in name)
    csv_path = match_candidates[0]
    print(f"[ingest] Using matches file: {csv_path}")
    df = pd.read_csv(csv_path, low_memory=False)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    # Common field normalization
    rename_map = {
        "home": "home_team",
        "home_team_name": "home_team",
        "hometeam": "home_team",
        "away": "away_team",
        "away_team_name": "away_team",
        "awayteam": "away_team",
        "home_score": "home_goals",
        "away_score": "away_goals",
        "fthome": "home_goals",
        "ftaway": "away_goals"
    }
    for k,v in rename_map.items():
        if k in df.columns and v not in df.columns:
            df.rename(columns={k:v}, inplace=True)

    # Outcome label
    if "home_goals" in df.columns and "away_goals" in df.columns:
        df["home_win"] = (df["home_goals"] > df["away_goals"]).astype(int)
    elif "result" in df.columns:
        df["home_win"] = df["result"].map({"H":1,"D":0,"A":0}).fillna(0).astype(int)
    else:
        raise ValueError("Matches dataset must have goals or a 'result' column.")

    # Minimal required columns
    required = ["home_team","away_team","home_win"]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    df.to_parquet(CLEAN / "matches.parquet", index=False)
    print("[ingest] wrote data/clean/matches.parquet")
    return df

def ingest_players():
    # Look in both vendor directories for players
    vendor_dirs = [RAW / "vendor_matches", RAW / "vendor_fc25_players"]
    candidates = []
    for vendor_dir in vendor_dirs:
        if vendor_dir.exists():
            candidates.extend(list(vendor_dir.rglob("*.csv")))
    
    if not candidates:
        print("[ingest] No players CSVs found under data/raw/vendor_matches or data/raw/vendor_fc25_players (optional)")
        return None
    
    # Filter for files that look like players (not matches)
    player_candidates = []
    for p in candidates:
        name_lower = p.name.lower()
        # Prefer files that are clearly player files
        if any(keyword in name_lower for keyword in ["player", "fc25", "sofifa"]):
            player_candidates.insert(0, p)  # Put at front
        # Skip files that are clearly match files
        elif "match" in name_lower:
            continue
        else:
            player_candidates.append(p)
    
    if not player_candidates:
        print("[ingest] No suitable player files found")
        return None
    
    # Use the first player candidate (prefer files with player/fc25/sofifa in name)
    csv_path = player_candidates[0]
    print(f"[ingest] Using players file: {csv_path}")
    df = pd.read_csv(csv_path, low_memory=False)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    # Normalize typical columns
    col_map = {
        "club": "club_name",
        "club_name_name": "club_name",
        "team": "club_name",
        "league": "league_name",
        "overall_rating": "overall",
        "ovr": "overall",
        "long_name": "player_name",
        "name": "player_name"
    }
    for k,v in col_map.items():
        if k in df.columns and v not in df.columns:
            df.rename(columns={k:v}, inplace=True)

    # Keep core subset
    keep = [c for c in ["player_name","overall","club_name","league_name","nation","gender","position"] if c in df.columns]
    if "overall" not in keep:
        # Attempt to find a numeric rating column
        for alt in ["rating","general","ability","value_overall","ooverall"]:
            if alt in df.columns:
                df.rename(columns={alt:"overall"}, inplace=True)
                keep = [c for c in keep] + ["overall"]
                break
    if not keep:
        keep = list(df.columns)  # fallback

    df = df[keep].copy()
    df.to_parquet(CLEAN / "players_fc25.parquet", index=False)
    print("[ingest] wrote data/clean/players_fc25.parquet")
    return df

if __name__ == "__main__":
    ingest_matches()
    ingest_players()
