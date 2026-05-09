import json
import os
import random
import time
from dataclasses import dataclass

import numpy as np
import torch

from nim_bayes.features import feature_vector
from nim_bayes.game import (
    apply_action,
    canonical_state,
    is_terminal,
    legal_actions,
    random_n_pile_state,
)


@dataclass
class Transition:
    state: tuple
    action: tuple
    reward: float


def sample_action_from_theta(state, theta_np, feature_names, explore_eps=0.10):
    actions = legal_actions(state)

    if random.random() < explore_eps:
        return random.choice(actions)

    logits = []
    for action in actions:
        phi = feature_vector(state, action, feature_names)
        logits.append(float(np.dot(theta_np, phi)))

    logits = np.array(logits, dtype=np.float32)
    logits = logits - logits.max()
    probs = np.exp(logits)
    probs = probs / probs.sum()

    return actions[int(np.random.choice(len(actions), p=probs))]


def greedy_action_from_theta(state, theta_np, feature_names):
    actions = legal_actions(state)
    scores = [
        float(np.dot(theta_np, feature_vector(state, action, feature_names)))
        for action in actions
    ]
    return actions[int(np.argmax(scores))]


def play_episode_against_random(theta_np, start_state, agent_starts, explore_eps, feature_names):
    state = canonical_state(start_state)
    agent_turn = agent_starts
    trajectory = []

    while not is_terminal(state):
        if agent_turn:
            action = sample_action_from_theta(state, theta_np, feature_names, explore_eps)
            trajectory.append((state, action))
            state = apply_action(state, action)

            if is_terminal(state):
                return [Transition(s, a, 1.0) for s, a in trajectory], 1
        else:
            action = random.choice(legal_actions(state))
            state = apply_action(state, action)

            if is_terminal(state):
                return [Transition(s, a, -1.0) for s, a in trajectory], -1

        agent_turn = not agent_turn

    return [Transition(s, a, -1.0) for s, a in trajectory], -1


def generate_dataset(num_episodes, num_piles, max_pile_size, feature_names, explore_eps=0.10):
    init_theta = np.zeros(len(feature_names), dtype=np.float32)
    dataset = []
    wins = 0

    for _ in range(num_episodes):
        start_state = random_n_pile_state(num_piles, max_pile_size, allow_zero=False)
        agent_starts = random.choice([True, False])

        trajectory, outcome = play_episode_against_random(
            theta_np=init_theta,
            start_state=start_state,
            agent_starts=agent_starts,
            explore_eps=explore_eps,
            feature_names=feature_names,
        )

        dataset.extend(trajectory)
        wins += int(outcome == 1)

    print(f"Generated {len(dataset)} transitions from {num_episodes} episodes")
    print(f"Raw training win rate during generation: {wins / num_episodes:.3f}")
    return dataset


def build_tensor_dataset(dataset, feature_names, device):
    feature_dim = len(feature_names)
    n = len(dataset)
    max_actions = max(len(legal_actions(item.state)) for item in dataset)

    all_action_features = np.zeros((n, max_actions, feature_dim), dtype=np.float32)
    action_mask = np.zeros((n, max_actions), dtype=np.float32)
    chosen_action_index = np.zeros(n, dtype=np.int64)
    rewards = np.zeros(n, dtype=np.float32)

    for i, item in enumerate(dataset):
        actions = legal_actions(item.state)
        for j, action in enumerate(actions):
            all_action_features[i, j] = feature_vector(item.state, action, feature_names)
            action_mask[i, j] = 1.0
            if action == item.action:
                chosen_action_index[i] = j
        rewards[i] = item.reward

    return {
        "all_action_features": torch.tensor(all_action_features, device=device),
        "action_mask": torch.tensor(action_mask, device=device),
        "chosen_action_index": torch.tensor(chosen_action_index, device=device),
        "rewards": torch.tensor(rewards, device=device),
        "max_actions": max_actions,
        "n": n,
    }


class BatchedBayesianNimMH:
    def __init__(self, feature_dim, prior_config, likelihood_scale=5.0, proposal_std=0.08, device=None):
        self.feature_dim = feature_dim
        self.prior_config = prior_config
        self.likelihood_scale = likelihood_scale
        self.proposal_std = proposal_std
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def log_prior_batch(self, theta_batch):
        cfg = self.prior_config
        prior_type = cfg["type"]

        if prior_type == "normal":
            mean = torch.full((self.feature_dim,), float(cfg["mean"]), device=self.device)
            var = float(cfg["std"]) ** 2
            return -0.5 * torch.sum((theta_batch - mean) ** 2, dim=1) / var

        if prior_type == "half_normal":
            var = float(cfg["std"]) ** 2
            invalid = (theta_batch < 0).any(dim=1)
            logp = -0.5 * torch.sum(theta_batch ** 2, dim=1) / var
            logp[invalid] = -1e12
            return logp

        if prior_type == "truncated_normal":
            mean = float(cfg["mean"])
            var = float(cfg["std"]) ** 2
            lower = float(cfg["lower"])
            upper = float(cfg["upper"])
            invalid = ((theta_batch < lower) | (theta_batch > upper)).any(dim=1)
            logp = -0.5 * torch.sum((theta_batch - mean) ** 2, dim=1) / var
            logp[invalid] = -1e12
            return logp

        raise ValueError(f"Unknown prior type: {prior_type}")

    def log_likelihood_batch(self, theta_batch, tensor_data):
        feats = tensor_data["all_action_features"]
        mask = tensor_data["action_mask"]
        chosen_idx = tensor_data["chosen_action_index"]
        rewards = tensor_data["rewards"]

        logits = torch.einsum("kd,nad->kna", theta_batch, feats)
        logits = torch.where(mask.unsqueeze(0) > 0, logits, torch.tensor(-1e9, device=self.device))
        log_probs = torch.log_softmax(logits, dim=2)

        chosen_idx_expand = chosen_idx.view(1, -1, 1).expand(theta_batch.shape[0], -1, 1)
        chosen_log_probs = torch.gather(log_probs, dim=2, index=chosen_idx_expand).squeeze(2)
        weighted = self.likelihood_scale * rewards.unsqueeze(0) * chosen_log_probs
        return torch.sum(weighted, dim=1)

    def log_posterior_batch(self, theta_batch, tensor_data):
        return self.log_prior_batch(theta_batch) + self.log_likelihood_batch(theta_batch, tensor_data)

    def metropolis_hastings_batched(self, tensor_data, num_samples, burn_in, thin, parallel_chains, record_every=50):
        current = torch.zeros((parallel_chains, self.feature_dim), device=self.device)
        current_lp = self.log_posterior_batch(current, tensor_data)

        kept = []
        accepted_total = 0
        total_props = 0
        trace_steps = []
        trace_acceptance = []
        trace_theta_mean = []
        trace_logpost_mean = []

        for step in range(num_samples):
            proposal = current + self.proposal_std * torch.randn_like(current)
            proposal_lp = self.log_posterior_batch(proposal, tensor_data)
            log_alpha = proposal_lp - current_lp
            accept = torch.log(torch.rand(parallel_chains, device=self.device)) < log_alpha

            current = torch.where(accept.unsqueeze(1), proposal, current)
            current_lp = torch.where(accept, proposal_lp, current_lp)

            accepted_total += accept.sum().item()
            total_props += parallel_chains

            if step >= burn_in and (step - burn_in) % thin == 0:
                kept.append(current.detach().cpu())

            if (step + 1) % record_every == 0:
                trace_steps.append(step + 1)
                trace_acceptance.append(accepted_total / total_props)
                trace_theta_mean.append(current.mean(dim=0).detach().cpu().numpy())
                trace_logpost_mean.append(current_lp.mean().item())

            if (step + 1) % 500 == 0:
                print(f"Step {step + 1}/{num_samples} | acceptance={accepted_total / total_props:.4f}")

        samples = torch.cat(kept, dim=0)
        posterior_mean = samples.mean(dim=0)

        return {
            "samples": samples,
            "posterior_mean": posterior_mean,
            "acceptance_rate": accepted_total / total_props,
            "trace_steps": np.array(trace_steps),
            "trace_acceptance": np.array(trace_acceptance),
            "trace_theta_mean": np.array(trace_theta_mean),
            "trace_logpost_mean": np.array(trace_logpost_mean),
        }


def evaluate_theta(theta_np, num_games, num_piles, max_pile_size, feature_names):
    wins = 0

    for _ in range(num_games):
        state = random_n_pile_state(num_piles, max_pile_size, allow_zero=False)
        agent_turn = random.choice([True, False])

        while not is_terminal(state):
            if agent_turn:
                action = greedy_action_from_theta(state, theta_np, feature_names)
            else:
                action = random.choice(legal_actions(state))

            state = apply_action(state, action)

            if is_terminal(state):
                wins += int(agent_turn)
                break

            agent_turn = not agent_turn

    return wins / num_games


def run_experiment_for_n(output_dir, num_piles, max_pile_size, num_episodes, num_samples, burn_in, thin,
                         parallel_chains, explore_eps, prior_config, feature_names, feature_set_name,
                         eval_games, device):
    print("\n" + "=" * 80)
    print(f"n = {num_piles}")
    print(f"prior = {prior_config['name']}")
    print(f"features = {feature_set_name}")
    print("=" * 80)

    dataset = generate_dataset(num_episodes, num_piles, max_pile_size, feature_names, explore_eps)
    tensor_data = build_tensor_dataset(dataset, feature_names, device)

    sampler = BatchedBayesianNimMH(
        feature_dim=len(feature_names),
        prior_config=prior_config,
        likelihood_scale=5.0,
        proposal_std=0.08,
        device=device,
    )

    start_time = time.time()
    mh_result = sampler.metropolis_hastings_batched(
        tensor_data=tensor_data,
        num_samples=num_samples,
        burn_in=burn_in,
        thin=thin,
        parallel_chains=parallel_chains,
    )
    elapsed = time.time() - start_time

    theta_mean = mh_result["posterior_mean"].numpy()
    win_rate = evaluate_theta(theta_mean, eval_games, num_piles, max_pile_size, feature_names)

    result = {
        "num_piles": num_piles,
        "feature_set": feature_set_name,
        "feature_names": feature_names,
        "prior_config": prior_config,
        "acceptance_rate": float(mh_result["acceptance_rate"]),
        "eval_win_rate": float(win_rate),
        "elapsed_seconds": float(elapsed),
        "num_transitions": int(tensor_data["n"]),
        "max_actions": int(tensor_data["max_actions"]),
        "theta_mean": theta_mean,
        "samples": mh_result["samples"].numpy(),
        "trace_steps": mh_result["trace_steps"],
        "trace_acceptance": mh_result["trace_acceptance"],
        "trace_theta_mean": mh_result["trace_theta_mean"],
        "trace_logpost_mean": mh_result["trace_logpost_mean"],
    }

    exp_dir = os.path.join(output_dir, f"features_{feature_set_name}", f"prior_{prior_config['name']}", f"n_{num_piles}")
    os.makedirs(exp_dir, exist_ok=True)

    result_json = dict(result)
    result_json.pop("samples")
    result_json["theta_mean"] = theta_mean.tolist()

    with open(os.path.join(exp_dir, "results.json"), "w") as f:
        json.dump(result_json, f, indent=2)

    np.save(os.path.join(exp_dir, "theta_mean.npy"), theta_mean)
    np.save(os.path.join(exp_dir, "posterior_samples.npy"), result["samples"])
    np.save(os.path.join(exp_dir, "trace_steps.npy"), result["trace_steps"])
    np.save(os.path.join(exp_dir, "trace_acceptance.npy"), result["trace_acceptance"])
    np.save(os.path.join(exp_dir, "trace_theta_mean.npy"), result["trace_theta_mean"])
    np.save(os.path.join(exp_dir, "trace_logpost_mean.npy"), result["trace_logpost_mean"])

    print("Saved experiment to:", exp_dir)
    return result
