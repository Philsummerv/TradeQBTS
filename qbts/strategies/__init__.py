from .base import REGISTRY, Strategy  # noqa: F401
from . import intraday, swing  # noqa: F401  (registers strategies)


def get(name: str) -> Strategy:
    try:
        return REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown strategy {name!r}; choose from {sorted(REGISTRY)}") from None


def for_interval(interval: str) -> list[Strategy]:
    return [s for s in REGISTRY.values() if interval in s.intervals]
