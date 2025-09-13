\
from pathlib import Path
import pandas as pd
from team_matcher import TeamNameMatcher

CLEAN = Path("data/clean")
CLEAN.mkdir(parents=True, exist_ok=True)

def canonicalize_club_names(players: pd.DataFrame) -> pd.DataFrame:
    if players is None or players.empty:
        return players
    df = players.copy()
    if "club_name" not in df.columns:
        # Try common fallbacks
        for alt in ["team","club"]:
            if alt in df.columns:
                df["club_name"] = df[alt]
                break
    # strip whitespace
    df["club_name"] = df["club_name"].astype(str).str.strip()
    return df

def compute_team_strength_topxi(players: pd.DataFrame) -> pd.DataFrame:
    """Compute Top-XI strength per club by taking the 11 highest 'overall' ratings per club."""
    if players is None or players.empty or "overall" not in players.columns:
        return pd.DataFrame(columns=["club_name","team_strength_topxi"])
    df = canonicalize_club_names(players)
    df["overall"] = pd.to_numeric(df["overall"], errors="coerce")
    df = df.dropna(subset=["club_name","overall"])

    # rank within club and take top 11
    df["rk"] = df.groupby("club_name")["overall"].rank(method="first", ascending=False)
    topxi = df[df["rk"] <= 11].groupby("club_name")["overall"].mean().reset_index()
    topxi.rename(columns={"overall":"team_strength_topxi"}, inplace=True)
    
    # Add average rating of all players (minor improvement)
    avg_rating = df.groupby("club_name")["overall"].mean().reset_index()
    avg_rating.rename(columns={"overall":"team_strength_avg"}, inplace=True)
    
    # Merge both features
    result = topxi.merge(avg_rating, on="club_name", how="left")
    return result

def merge_strength(matches: pd.DataFrame, strength: pd.DataFrame) -> pd.DataFrame:
    m = matches.copy()
    if "home_team" not in m.columns or "away_team" not in m.columns:
        raise ValueError("matches dataframe must contain home_team and away_team")
    for col in ["home_team","away_team"]:
        m[col] = m[col].astype(str).str.strip()

    # Build matcher from observed team names in players strength
    canonical = strength["club_name"].dropna().astype(str).unique().tolist()
    matcher = TeamNameMatcher(canonical).build_index()

    # Map home/away teams to canonical names
    map_home = matcher.map_series(m["home_team"])
    map_away = matcher.map_series(m["away_team"])
    m["home_team_mapped"] = m["home_team"].map(map_home).fillna(m["home_team"])
    m["away_team_mapped"] = m["away_team"].map(map_away).fillna(m["away_team"])

    m = m.merge(strength, how="left", left_on="home_team_mapped", right_on="club_name")\
         .rename(columns={"team_strength_topxi":"home_strength", "team_strength_avg":"home_strength_avg"})\
         .drop(columns=["club_name"])
    m = m.merge(strength, how="left", left_on="away_team_mapped", right_on="club_name")\
         .rename(columns={"team_strength_topxi":"away_strength", "team_strength_avg":"away_strength_avg"})\
         .drop(columns=["club_name"])

    # Fill missing strengths with global mean
    for col in ["home_strength","away_strength","home_strength_avg","away_strength_avg"]:
        if col in m.columns:
            m[col] = m[col].fillna(m[col].mean())
    
    # Add strength ratio feature (minor improvement)
    if "home_strength" in m.columns and "away_strength" in m.columns:
        m["strength_ratio"] = m["home_strength"] / (m["away_strength"] + 1e-8)  # Add small epsilon to avoid division by zero
    
    # Add average strength ratio feature (minor improvement)
    if "home_strength_avg" in m.columns and "away_strength_avg" in m.columns:
        m["strength_ratio_avg"] = m["home_strength_avg"] / (m["away_strength_avg"] + 1e-8)
    
    return m

if __name__ == "__main__":
    matches = pd.read_parquet(CLEAN / "matches.parquet")
    players = None
    if (CLEAN / "players_fc25.parquet").exists():
        players = pd.read_parquet(CLEAN / "players_fc25.parquet")
    topxi = compute_team_strength_topxi(players) if players is not None else pd.DataFrame(columns=["club_name","team_strength_topxi","team_strength_avg"])
    merged = merge_strength(matches, topxi)
    merged.to_parquet(CLEAN / "matches_with_strength.parquet", index=False)
    print("[features] wrote data/clean/matches_with_strength.parquet (Top-XI strength)")
