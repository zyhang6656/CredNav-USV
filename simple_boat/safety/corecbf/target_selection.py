"""Target selection shared by the CoReCBF evaluation protocols."""


def retained_ids(entered, previous, distances, limit):
    """Retain previously gated targets while they remain within the distance limit."""
    retained = {
        target
        for target in previous
        if target in distances and distances[target] <= limit
    }
    return tuple(sorted(set(entered) | retained))
