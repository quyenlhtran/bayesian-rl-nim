import random
from functools import lru_cache

import numpy as np

from nim_bayes.features import feature_vector
from nim_bayes.game import apply_action, canonical_state, is_terminal, legal_actions, nim_sum, random_n_pile_state


def bayesian_action(state, theta_np, feature_names):
    actions = legal_actions(state)
    scores = [float(np.dot(theta_np, feature_vector(state, action, feature_names))) for action in actions]
    return actions[int(np.argmax(scores))]


def random_policy_action(state):
    return random.choice(legal_actions(state))


def greedy_reduction_action(state):
    actions = legal_actions(state)
    return max(actions, key=lambda action: (state[action[0]], action[1]))


def nim_sum_optimal_action(state):
    actions = legal_actions(state)
    for action in actions:
        if nim_sum(apply_action(state, action)) == 0:
            return action
    return random.choice(actions)


@lru_cache(maxsize=None)
def minimax_value(state):
    state = canonical_state(state)
    if is_terminal(state):
        return -1

    for action in legal_actions(state):
        if minimax_value(apply_action(state, action)) == -1:
            return 1
    return -1


def minimax_action(state):
    actions = legal_actions(state)
    for action in actions:
        if minimax_value(apply_action(state, action)) == -1:
            return action
    return random.choice(actions)


@lru_cache(maxsize=None)
def alpha_beta_value(state):
    state = canonical_state(state)
    if is_terminal(state):
        return -1

    for action in legal_actions(state):
        if alpha_beta_value(apply_action(state, action)) == -1:
            return 1
    return -1


def alpha_beta_action(state):
    actions = legal_actions(state)
    for action in actions:
        if alpha_beta_value(apply_action(state, action)) == -1:
            return action
    return random.choice(actions)


def state_action_key(state, action):
    return canonical_state(state), action


def q_learning_select_action(state, q_table, epsilon):
    actions = legal_actions(state)
    if random.random() < epsilon:
        return random.choice(actions)

    q_values = [q_table.get(state_action_key(state, action), 0.0) for action in actions]
    return actions[int(np.argmax(q_values))]


def train_tabular_q_learning(num_piles, max_pile_size, num_episodes=4000, alpha=0.10, gamma=0.95,
                             epsilon_start=0.30, epsilon_end=0.05):
    q_table = {}

    for episode in range(num_episodes):
        epsilon = epsilon_end + (epsilon_start - epsilon_end) * (1.0 - episode / max(num_episodes - 1, 1))
        state = random_n_pile_state(num_piles, max_pile_size)
        agent_turn = random.choice([True, False])
        last_agent_state = None
        last_agent_action = None

        while not is_terminal(state):
            if agent_turn:
                action = q_learning_select_action(state, q_table, epsilon)
                next_state = apply_action(state, action)
                last_agent_state = state
                last_agent_action = action

                if is_terminal(next_state):
                    key = state_action_key(state, action)
                    old_q = q_table.get(key, 0.0)
                    q_table[key] = old_q + alpha * (1.0 - old_q)
                    break

                state = next_state

            else:
                action = random.choice(legal_actions(state))
                next_state = apply_action(state, action)

                if is_terminal(next_state):
                    if last_agent_state is not None:
                        key = state_action_key(last_agent_state, last_agent_action)
                        old_q = q_table.get(key, 0.0)
                        q_table[key] = old_q + alpha * (-1.0 - old_q)
                    break

                if last_agent_state is not None:
                    best_next_q = max(
                        q_table.get(state_action_key(next_state, next_action), 0.0)
                        for next_action in legal_actions(next_state)
                    )
                    key = state_action_key(last_agent_state, last_agent_action)
                    old_q = q_table.get(key, 0.0)
                    q_table[key] = old_q + alpha * (gamma * best_next_q - old_q)

                state = next_state

            agent_turn = not agent_turn

    return q_table


def q_learning_action(state, q_table):
    actions = legal_actions(state)
    q_values = [q_table.get(state_action_key(state, action), 0.0) for action in actions]
    return actions[int(np.argmax(q_values))]
