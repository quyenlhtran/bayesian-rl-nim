import random

State = tuple
Action = tuple


def canonical_state(state):
    return tuple(sorted(state))


def is_terminal(state):
    return all(x == 0 for x in state)


def nim_sum(state):
    result = 0
    for x in state:
        result ^= x
    return result


def legal_actions(state):
    actions = []
    for pile_index, pile_size in enumerate(state):
        for remove_count in range(1, pile_size + 1):
            actions.append((pile_index, remove_count))
    return actions


def apply_action(state, action):
    pile_index, remove_count = action
    piles = list(state)

    if pile_index < 0 or pile_index >= len(piles):
        raise ValueError("Invalid pile index")
    if remove_count < 1 or remove_count > piles[pile_index]:
        raise ValueError("Invalid remove_count")

    piles[pile_index] -= remove_count
    return canonical_state(tuple(piles))


def is_optimal_move_nim(state, action):
    next_state = apply_action(state, action)
    return nim_sum(next_state) == 0


def optimal_actions_nim(state):
    actions = legal_actions(state)
    optimal = [action for action in actions if is_optimal_move_nim(state, action)]
    return optimal if len(optimal) > 0 else actions


def random_n_pile_state(num_piles, max_pile_size, allow_zero=False):
    if allow_zero:
        state = tuple(random.randint(0, max_pile_size) for _ in range(num_piles))
        while is_terminal(state):
            state = tuple(random.randint(0, max_pile_size) for _ in range(num_piles))
    else:
        state = tuple(random.randint(1, max_pile_size) for _ in range(num_piles))

    return canonical_state(state)
