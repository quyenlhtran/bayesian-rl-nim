# Bayesian Reinforcement Learning for Nim

This repository contains experiments for learning policies for the n-pile Nim game using a feature-based Bayesian reinforcement learning model with Metropolis-Hastings posterior sampling. Experimental results and figures are not included in the repository due to storage size.
They can be reproduced using the scripts in `scripts/`.

## Structure

```text
configs/        Experiment configuration files
src/nim_bayes/  Reusable Nim, feature, Bayesian model, baseline, evaluation, and plotting code
scripts/        Scripts for running experiments, baselines, and figures
```

## Run experiments

```bash
python scripts/run_experiments.py --config configs/experiment_config.json
```

## Run baselines

```bash
python scripts/run_baselines.py --config configs/baseline_config.json
```

## Make figures

```bash
python scripts/make_figures.py --run-dir results/<run_name> --baseline-csv results/baseline_results/all_baseline_comparison_table.csv
```
