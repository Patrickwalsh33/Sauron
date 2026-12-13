"""Whether a serve has a racket hit, with the reasons shown on the verdict."""

from dataclasses import dataclass


@dataclass(frozen=True, eq=False)
class HitDecision:
    """Whether the serve has a racket hit, and the reasons for it."""

    is_hit: bool
    reasons: list[str]
