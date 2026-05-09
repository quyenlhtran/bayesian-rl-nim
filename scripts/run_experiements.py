import argparse
import json
import os
import pickle
import random
from datetime import datetime

import numpy as np
import pandas as pd
import torch

from nim_bayes.bayesian_model import run_experiment_for_n
from nim_bayes.features import FEATURE_SETS


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiment_config.json")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = json.load(f)

    set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    run_name = cfg["run_name"] or f"n_pile_nim_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    output_dir = os.path.join(cfg["output_root"], run_name)
    os.makedirs(output_dir, exist_ok=True)

    all_results = {}

    for feature_set_name in cfg["feature_experiments"]:
        feature_names = FEATURE_SETS[feature_set_name]

        for prior_config in cfg["prior_configs"]:
            for n in cfg["n_values"]:
                key = f"features={feature_set_name}_prior={prior_config['name']}_n={n}"

                all_results[key] = run_experiment_for_n(
                    output_dir=output_dir,
                    num_piles=n,
                    max_pile_size=cfg["max_pile_size"],
                    num_episodes=cfg["num_episodes"],
                    num_samples=cfg["num_samples"],
                    burn_in=cfg["burn_in"],
                    thin=cfg["thin"],
                    parallel_chains=cfg["parallel_chains"],
                    explore_eps=cfg["explore_eps"],
                    prior_config=prior_config,
                    feature_names=feature_names,
                    feature_set_name=feature_set_name,
                    eval_games=cfg["eval_games"],
                    device=device,
                )

    summary_rows = []
    for key, result in all_results.items():
        summary_rows.append({
            "key": key,
            "n": result["num_piles"],
            "feature_set": result["feature_set"],
            "prior": result["prior_config"]["name"],
            "acceptance_rate": result["acceptance_rate"],
            "eval_win_rate": result["eval_win_rate"],
            "elapsed_seconds": result["elapsed_seconds"],
            "num_transitions": result["num_transitions"],
            "max_actions": result["max_actions"],
        })

    summary_df = pd.DataFrame(summary_rows).sort_values(["feature_set", "prior", "n"])
    summary_df.to_csv(os.path.join(output_dir, "prior_feature_ablation_summary.csv"), index=False)

    summary_json = {}
    for key, result in all_results.items():
        summary_json[key] = {
            "num_piles": result["num_piles"],
            "feature_set": result["feature_set"],
            "feature_names": result["feature_names"],
            "prior_config": result["prior_config"],
            "acceptance_rate": result["acceptance_rate"],
            "eval_win_rate": result["eval_win_rate"],
            "elapsed_seconds": result["elapsed_seconds"],
            "num_transitions": result["num_transitions"],
            "max_actions": result["max_actions"],
            "theta_mean": result["theta_mean"].tolist(),
        }

    with open(os.path.join(output_dir, "prior_feature_ablation_summary.json"), "w") as f:
        json.dump(summary_json, f, indent=2)

    with open(os.path.join(output_dir, "prior_feature_ablation_results.pkl"), "wb") as f:
        pickle.dump(all_results, f)

    print("Saved run to:", output_dir)


if __name__ == "__main__":
    main()
