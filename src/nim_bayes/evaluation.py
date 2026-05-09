import random
import time

from nim_bayes.baselines import (
    alpha_beta_action,
    bayesian_action,
    greedy_reduction_action,
    minimax_action,
    nim_sum_optimal_action,
    q_learning_action,
    random_policy_action,
)
from nim_bayes.game import apply_action, is_terminal, random_n_pile_state


def select_action(policy_name, state, theta_np=None, feature_names=None, q_table=None):
    if policy_name == "Bayesian MCMC":
        return bayesian_action(state, theta_np, feature_names)
    if policy_name == "Random":
        return random_policy_action(state)
    if policy_name == "Greedy reduction":
        return greedy_reduction_action(state)
    if policy_name == "Nim-sum optimal":
        return nim_sum_optimal_action(state)
    if policy_name == "Minimax":
        return minimax_action(state)
    if policy_name == "Alpha-beta pruning":
        return alpha_beta_action(state)
    if policy_name == "Tabular Q-learning":
        return q_learning_action(state, q_table)

    raise ValueError(f"Unknown policy: {policy_name}")


def evaluate_policy(policy_name, num_games, num_piles, max_pile_size, theta_np=None, feature_names=None, q_table=None):
    wins = 0
    start_time = time.time()

    for _ in range(num_games):
        state = random_n_pile_state(num_piles, max_pile_size)
        agent_turn = random.choice([True, False])

        while not is_terminal(state):
            if agent_turn:
                action = select_action(policy_name, state, theta_np, feature_names, q_table)
            else:
                action = random_policy_action(state)

            state = apply_action(state, action)

            if is_terminal(state):
                wins += int(agent_turn)
                break

            agent_turn = not agent_turn

    elapsed = time.time() - start_time
    return wins / num_games, elapsed
