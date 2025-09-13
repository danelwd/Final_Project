.PHONY: all ingest eda features train infer value clean

all: ingest eda features train
	@echo 'Pipeline complete.'

ingest:
	python src/ingest.py

eda:
	python src/eda.py

features:
	python src/features.py

train:
	python src/train.py

infer:
	# Example usage: make infer HOME="Real Madrid" AWAY="Barcelona" SEASON="2024/2025"
	python src/infer.py --home_team "$(HOME)" --away_team "$(AWAY)" --season "$(SEASON)"

value:
	# Example usage: make value ARGS='--home_team "Real Madrid" --away_team "Barcelona" --odds_home 2.10'
	python src/value_bets.py $(ARGS)

clean:
	rm -rf data/clean artifacts
