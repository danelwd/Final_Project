\
from __future__ import annotations
import json, os
from pathlib import Path
from dotenv import load_dotenv
from crewai import Crew, Process
from .agents import (
    IngestionAgent, ProfilingAgent, InsightsAgent,
    FeatureEngineerAgent, TrainingAgent, ModelCardAgent
)
from .tasks import (
    IngestTask, EDAContractTask, InsightsTask, AnalystValidationTask,
    FeatureTask, TrainEvalTask, ModelCardTask, ScientistValidationTask
)

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts"
load_dotenv(ROOT / ".env", override=False)

def wire_analyst_crew() -> Crew:
    IngestTask.agent = IngestionAgent
    EDAContractTask.agent = ProfilingAgent
    InsightsTask.agent = InsightsAgent
    AnalystValidationTask.agent = ProfilingAgent
    return Crew(
        agents=[IngestionAgent, ProfilingAgent, InsightsAgent],
        tasks=[IngestTask, EDAContractTask, InsightsTask, AnalystValidationTask],
        process=Process.sequential,
        verbose=True,
    )

def wire_scientist_crew() -> Crew:
    FeatureTask.agent = FeatureEngineerAgent
    TrainEvalTask.agent = TrainingAgent
    ModelCardTask.agent = ModelCardAgent
    ScientistValidationTask.agent = TrainingAgent
    return Crew(
        agents=[FeatureEngineerAgent, TrainingAgent, ModelCardAgent],
        tasks=[FeatureTask, TrainEvalTask, ModelCardTask, ScientistValidationTask],
        process=Process.sequential,
        verbose=True,
    )

def _update_model_card():
    # Lightweight sync: append metrics to model_card.md
    metrics_path = ART / "metrics.json"
    card_path = ART / "model_card.md"
    if metrics_path.exists() and card_path.exists():
        metrics = json.loads(metrics_path.read_text())
        block = f"\n\n## Latest Metrics (auto)\nROC-AUC: {metrics.get('roc_auc')}\nTrain set: {metrics.get('n_train')}, Test set: {metrics.get('n_test')}\n"
        with card_path.open('a', encoding='utf-8') as f:
            f.write(block)

def run_all():
    analyst = wire_analyst_crew()
    analyst.kickoff()

    # Create default dataset_contract.json if missing
    dc = ROOT / "dataset_contract.json"
    if not dc.exists():
        dc.write_text(json.dumps({
            "name": "EA FC25 Betting Advisor unified dataset",
            "version": "0.1.1",
            "entities": {
                "match": {"primary_key": ["match_id"], "required_columns": ["date","home_team","away_team","home_goals","away_goals","competition","season"]},
                "player": {"primary_key": ["player_id"], "required_columns": ["player_name","overall","club_name","league_name","nation"]},
            },
        }, indent=2), encoding="utf-8")

    scientist = wire_scientist_crew()
    scientist.kickoff()
    _update_model_card()

if __name__ == "__main__":
    run_all()
