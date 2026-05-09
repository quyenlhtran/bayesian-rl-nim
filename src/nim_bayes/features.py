import numpy as np

from nim_bayes.game import apply_action, nim_sum


FEATURE_SETS = {
    "full": [
        "bias",
        "makes_nimsum_zero",
        "wins_now",
        "reduces_total",
        "removes_large",
        "normalized_remove",
        "progress",
        "chosen_largest_pile",
        "normalized_nim_before",
        "low_nim_after",
    ],
    "no_exact_nimsum": [
        "bias",
        "wins_now",
        "reduces_total",
        "removes_large",
        "normalized_remove",
        "progress",
        "chosen_largest_pile",
    ],
    "no_nim_information": [
        "bias",
        "wins_now",
        "reduces_total",
        "removes_large",
        "normalized_remove",
        "progress",
        "chosen_largest_pile",
    ],
}

FEATURE_DISPLAY_NAMES = {
    "bias": "bias",
    "makes_nimsum_zero": "nim=0",
    "wins_now": "win_now",
    "reduces_total": "reduce_total",
    "removes_large": "remove>=2",
    "normalized_remove": "norm_remove",
    "progress": "progress",
    "chosen_largest_pile": "largest_pile",
    "normalized_nim_before": "nim_before",
    "low_nim_after": "low_nim_after",
}

FEATURE_LABELS = {
    "full": "Full features",
    "no_exact_nimsum": "Remove exact nim-sum",
    "no_nim_information": "Smaller feature subset",
}


def feature_vector(state, action, feature_names):
    pile_index, remove_count = action
    next_state = apply_action(state, action)

    total_before = sum(state)
    total_after = sum(next_state)

    nim_before = nim_sum(state)
    nim_after = nim_sum(next_state)

    max_pile_before = max(state) if max(state) > 0 else 1
    chosen_pile_size = state[pile_index]

    values = {
        "bias": 1.0,
        "makes_nimsum_zero": 1.0 if nim_after == 0 else 0.0,
        "wins_now": 1.0 if total_after == 0 else 0.0,
        "reduces_total": 1.0 if total_after < total_before else 0.0,
        "removes_large": 1.0 if remove_count >= 2 else 0.0,
        "normalized_remove": remove_count / max(chosen_pile_size, 1),
        "progress": 1.0 - total_after / max(total_before, 1),
        "chosen_largest_pile": 1.0 if chosen_pile_size == max_pile_before else 0.0,
        "normalized_nim_before": nim_before / max(total_before, 1),
        "low_nim_after": 1.0 - nim_after / max(total_before, 1),
    }

    return np.array([values[name] for name in feature_names], dtype=np.float32)
