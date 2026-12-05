"""Statistics for paired navigation outcomes."""
import math


def exact_mcnemar(left, right) -> dict[str, int | float]:
    left = [int(value) for value in left]
    right = [int(value) for value in right]
    if len(left) != len(right):
        raise ValueError(
            "paired McNemar inputs must have equal length"
        )
    left_only = sum(
        a == 1 and b == 0 for a, b in zip(left, right)
    )
    right_only = sum(
        a == 0 and b == 1 for a, b in zip(left, right)
    )
    discordant = left_only + right_only
    if discordant == 0:
        p_value = 1.0
    else:
        tail = sum(
            math.comb(discordant, k)
            for k in range(min(left_only, right_only) + 1)
        )
        p_value = min(1.0, 2.0 * tail / (2.0**discordant))
    return {
        "left_only_success": int(left_only),
        "right_only_success": int(right_only),
        "discordant": int(discordant),
        "p_value_two_sided": float(p_value),
    }
