\
from crewai import Agent
import os

default_model = os.getenv("LLM_MODEL_OPENAI", "gpt-4o-mini")

# === Data Analyst Crew (≥3 agents) ===
IngestionAgent = Agent(
    role="Ingestion Engineer",
    goal="Ingest, clean, and normalize raw datasets into clean parquet files",
    backstory="Meticulous data engineer who specializes in schema normalization and reproducibility.",
    allow_delegation=False,
    verbose=True,
    model=default_model,
)

ProfilingAgent = Agent(
    role="Data Profiler",
    goal="Profile the cleaned data and produce EDA reports and a dataset contract",
    backstory="Analyst who turns messy data into trustworthy, well-documented assets.",
    allow_delegation=False,
    verbose=True,
    model=default_model,
)

InsightsAgent = Agent(
    role="Business Insights Analyst",
    goal="Write clear insights.md summarizing trends and descriptive findings from the EDA",
    backstory="Storyteller who translates data to business impact for stakeholders.",
    allow_delegation=False,
    verbose=True,
    model=default_model,
)

# === Data Scientist Crew (≥3 agents) ===
FeatureEngineerAgent = Agent(
    role="Feature Engineer",
    goal="Engineer features including Team Strength (Top-XI) and ensure datasets are merged and validated",
    backstory="ML practitioner focused on robust, leak-free feature pipelines.",
    allow_delegation=False,
    verbose=True,
    model=default_model,
)

TrainingAgent = Agent(
    role="Model Trainer",
    goal="Train, evaluate, and persist a calibrated classifier for home-win probability",
    backstory="Optimization nerd who ships reliable models with clean metrics.",
    allow_delegation=False,
    verbose=True,
    model=default_model,
)

ModelCardAgent = Agent(
    role="Model Documentation Writer",
    goal="Update model_card.md with metrics, caveats, intended use, and limitations",
    backstory="Responsible AI advocate who documents assumptions and risks clearly.",
    allow_delegation=False,
    verbose=True,
    model=default_model,
)
