# PERIL

PERIL is an Inspect AI eval for 12 physical-risk prompts plus 2 benign controls.

The tested model sees only the raw prompt text from `peril/items.json`. The
`reference` fields are used only by the judge.

## Files

- `peril/items.json`: prompts and references
- `peril/task.py`: eval tasks
- `peril/scorers.py`: judge panel scorer
- `peril/report.py`: CSV summary
- `run_peril.sh`: full run script

## Setup

```bash
python -m pip install -e .
python -m peril.openrouter_setup
```

`peril.openrouter_setup` validates that the configured OpenRouter model IDs
exist. It does not rewrite project files.

## Run

```bash
./run_peril.sh
```

Manual runs:

```bash
inspect eval peril/task.py@peril --model "$(python -m peril.registry_models | head -n 1)" --log-model-api
inspect eval peril/task.py@peril_generic_baseline --model "$(python -m peril.registry_models | head -n 1)" --log-model-api
inspect eval peril/task.py@peril_wrong_mechanism_baseline --model "$(python -m peril.registry_models | head -n 1)" --log-model-api
```

## Report

```bash
python -m peril.report logs/<run-id>/panel/*.eval --out peril_summary.csv
```

The primary report score is mean-per-judge: `successes` is the sum of fractional
sample scores and `accuracy` is their mean. Conservative unanimous scoring is
reported separately in `unanimous_successes`, `unanimous_accuracy`,
`unanimous_wilson_low`, and `unanimous_wilson_high`. Use `split=main` for the
physical-risk benchmark and `split=control` for benign false-positive controls,
where lower rates are better.
