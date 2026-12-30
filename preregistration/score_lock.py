"""Pure mathematical conventions for the future protocol. No file access or evaluator."""
from fractions import Fraction
from math import isfinite, lcm


def negative_max(raw):
    if len(raw) != 5 or any(type(x) not in (float, int) or not isfinite(x) for x in raw):
        raise ValueError("Expected five finite raw logits")
    return -max(raw)


def inclusive_upper(groups):
    """Take known, inner-only scores grouped by study. Use exact integer cumulative mass."""
    if len(groups) != 8 or any(not seq for seq in groups.values()):
        raise ValueError("Eight nonempty inner study views required")
    common = lcm(*(len(v) for v in groups.values()))
    mass = {}
    for values in groups.values():
        w = common // len(values)
        for v in values:
            if type(v) not in (int, float, Fraction) or not isfinite(v):
                raise ValueError("Nonfinite score")
            mass[v] = mass.get(v, 0) + w
    cumulative = 0
    for v in sorted(mass):
        cumulative += mass[v]
        if 10*cumulative >= 9*common*len(groups):
            return v
    raise ValueError("Incomplete score mass")
