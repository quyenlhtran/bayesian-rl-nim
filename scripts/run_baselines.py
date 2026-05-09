import argparse
import json
import os
import random
import time

import numpy as np
import pandas as pd

from nim_bayes.baselines import alpha_beta_value, minimax_value, train_tabular_q_learning
from nim_bayes.evaluation import evaluate_policy


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)


def load_bayesian_model(run_dir, feature_set, prior, n):
    exp_dir = os.path.join(run_dir, f"features_{feature_set}", f"prior_{prior}", f"n_{n}")

    with open(os.path.join(exp_dir, "results.json"), "r") as f:
        results = json.load(f)

    theta = np.load(os.path.join(exp_dir, "theta_mean.npy"))
    return theta, results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baseline_config.json")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = json.load(f)

    set_seed(cfg["seed"])
    os.makedirs(cfg["output_dir"], exist_ok=True)

    summary_path = os.path.join(cfg["bayesian_run_dir"], "prior_feature_ablation_summary.csv")
    summary_df = pd.read_csv(summary_path)

    model_rows = summary_df[
        (summary_df["feature_set"] == cfg["feature_set"]) &
        (summary_df["prior"] == cfg["prior"])
    ].sort_values("n")

    rows = []
    comparison_summary = {}

    for _, model_row in model_rows.iterrows():
        n = int(model_row["n"])
        theta, results = load_bayesian_model(cfg["bayesian_run_dir"], cfg["feature_set"], cfg["prior"], n)
        feature_names = results["feature_names"]
        max_pile_size = int(results.get("max_pile_size", 10))

        comparison_summary[n] = {"num_piles": n, "max_pile_size": max_pile_size, "methods": {}}

        q_table = None

        for method in cfg["methods"]:
            print(f"Evaluating {method} for n={n}")

            training_time = 0.0
            if method == "Tabular Q-learning":
                start = time.time()
                q_table = train_tabular_q_learning(
                    num_piles=n,
                    max_pile_size=max_pile_size,
                    num_episodes=cfg["q_learning_episodes"],
                )
                training_time = time.time() - start

            if method == "Minimax":
                minimax_value.cache_clear()
            if method == "Alpha-beta pruning":
                alpha_beta_value.cache_clear()

            win_rate, eval_time = evaluate_policy(
                policy_name=method,
                num_games=cfg["num_eval_games"],
                num_piles=n,
                max_pile_size=max_pile_size,
                theta_np=theta,
                feature_names=feature_names,
                q_table=q_table,
            )

            total_time = training_time + eval_time
            comparison_summary[n]["methods"][method] = {
                "win_rate": float(win_rate),
                "training_or_search_time": float(training_time),
                "evaluation_time": float(eval_time),
                "total_time": float(total_time),
            }

            rows.append({
                "n": n,
                "method": method,
                "win_rate": float(win_rate),
                "training_or_search_time": float(training_time),
                "evaluation_time": float(eval_time),
                "total_time": float(total_time),
            })

    with open(os.path.join(cfg["output_dir"], "all_baseline_comparison_summary.json"), "w") as f:
        json.dump(comparison_summary, f, indent=2)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(cfg["output_dir"], "all_baseline_comparison_table.csv"), index=False)

    with open(os.path.join(cfg["output_dir"], "all_baseline_comparison_table.tex"), "w") as f:
        f.write(df.to_latex(index=False, float_format="%.3f"))

    print("Saved baselines to:", cfg["output_dir"])


if __name__ == "__main__":
    main()
