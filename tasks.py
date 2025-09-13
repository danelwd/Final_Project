\
from crewai import Task
from . import tools as T

# === Analyst Tasks ===
IngestTask = Task(
    description="Run ingest to create cleaned parquet files from raw datasets.",
    agent=None,  # to be set by crew
    tools=[T.ingest],
    expected_output="Clean parquet files created under data/clean/",
)

EDAContractTask = Task(
    description="Profile data and produce EDA HTML reports and ensure dataset_contract.json exists.",
    agent=None,
    tools=[T.eda],
    expected_output="EDA HTML reports in artifacts/ and dataset_contract.json at repo root.",
)

InsightsTask = Task(
    description="Generate insights.md summarizing key descriptive findings.",
    agent=None,
    tools=[T.make_insights_md],
    expected_output="artifacts/insights.md summarizing trends and distributions.",
)

AnalystValidationTask = Task(
    description="Validate handoff artifacts for scientist crew.",
    agent=None,
    tools=[T.validate_analyst_handoff],
    expected_output="OK",
)

# === Scientist Tasks ===
FeatureTask = Task(
    description="Engineer features (Top-XI) and merge into matches_with_strength.parquet.",
    agent=None,
    tools=[T.features],
    expected_output="data/clean/matches_with_strength.parquet created.",
)

TrainEvalTask = Task(
    description="Train classifier and persist model & metrics.",
    agent=None,
    tools=[T.train],
    expected_output="artifacts/model.joblib and artifacts/metrics.json created.",
)

ModelCardTask = Task(
    description="Update model_card.md with latest metrics and caveats.",
    agent=None,
    tools=[],
    expected_output="artifacts/model_card.md updated with metrics from artifacts/metrics.json.",
)

ScientistValidationTask = Task(
    description="Validate final artifacts after training.",
    agent=None,
    tools=[T.validate_scientist_handoff],
    expected_output="OK",
)
