"""Film replay subpackage for five-way parity fuzzing, rollback replay, and benchmarks."""

from .contracts import (
    BenchmarkResult,
    CrossVersionContinuationReport,
    FiveWayParityReport,
    ModeOutcome,
    RollbackReplayReport,
)
from .service import FilmReplayService, generate_synthetic_roll_stream

__all__ = [
    "BenchmarkResult",
    "CrossVersionContinuationReport",
    "FilmReplayService",
    "FiveWayParityReport",
    "ModeOutcome",
    "RollbackReplayReport",
    "generate_synthetic_roll_stream",
]
