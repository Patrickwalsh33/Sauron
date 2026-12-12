from dataclasses import dataclass
from enum import StrEnum

from server.fuse.ballistic_fit import BallFit
from server.fuse.track_split import TrackBreak


class RuleStatus(StrEnum):
    PASS = "PASS"
    FAIL = "FAIL"
    SKIP = "SKIP"


@dataclass(frozen=True)
class RuleResult:
    """One rule's outcome and a sentence explaining it."""

    status: RuleStatus
    explanation: str

    def as_reason(self) -> str:
        """Return the line written into the verdict's reasons."""
        return f"{self.status} {self.explanation}"


@dataclass(frozen=True, eq=False)
class HitDecision:
    """Whether the serve has a valid racket hit, the flights around it, and every rule's reason."""

    is_hit: bool
    drop: BallFit | None
    post_bounce: BallFit | None
    outgoing: BallFit | None
    hit_break: TrackBreak | None
    reasons: list[str]
    first_detection_after_hit_ns: int | None = None
