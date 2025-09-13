\
from __future__ import annotations
import subprocess, shlex, json, os
from pathlib import Path
from crewai.tools import tool

ROOT = Path(__file__).resolve().parents[2]

def run_cmd(cmd: str) -> str:
    print(f"[tool] {cmd}")
    res = subprocess.run(shlex.split(cmd), capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed: {cmd}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
    return res.stdout.strip()

@tool("ingest")
def ingest() -> str:
    """Run ingest to create cleaned parquet files from raw datasets"""
    return run_cmd("python src/ingest.py")

@tool("eda")
def eda() -> str:
    """Profile data and produce EDA HTML reports"""
    return run_cmd("python src/eda.py")

@tool("features")
def features() -> str:
    """Engineer features including Team Strength (Top-XI)"""
    return run_cmd("python src/features.py")

@tool("train")
def train() -> str:
    """Train, evaluate, and persist a calibrated classifier"""
    return run_cmd("python src/train.py")

@tool("make_insights_md")
def make_insights_md() -> str:
    """Generate insights.md summarizing key descriptive findings"""
    # Produces a simple insights.md stub; in a real flow, the agent can rewrite this
    art = ROOT / "artifacts"
    art.mkdir(exist_ok=True)
    p = art / "insights.md"
    p.write_text("# Insights (Auto)\n\n- Home advantage is detectable.\n- Team Strength (Top-XI) correlates with win probability.\n", encoding="utf-8")
    return str(p)

@tool("validate_analyst_handoff")
def validate_analyst_handoff() -> str:
    """Validate handoff artifacts for scientist crew"""
    # Ensure core artifacts exist
    required = [
        "data/clean/matches.parquet",
        "artifacts/eda_matches.html",
        "dataset_contract.json"
    ]
    missing = [r for r in required if not (ROOT / r).exists()]
    if missing:
        raise RuntimeError(f"Analyst handoff validation failed. Missing: {missing}")
    return "OK"

@tool("validate_scientist_handoff")
def validate_scientist_handoff() -> str:
    """Validate final artifacts after training"""
    required = [
        "data/clean/matches_with_strength.parquet",
        "artifacts/model.joblib",
        "artifacts/metrics.json",
        "artifacts/model_card.md"
    ]
    missing = [r for r in required if not (ROOT / r).exists()]
    if missing:
        raise RuntimeError(f"Scientist handoff validation failed. Missing: {missing}")
    return "OK"
