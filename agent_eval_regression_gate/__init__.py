"""Agent Eval Regression Gate: paired suite comparator and deterministic CI verdict engine."""
from .core import (
    EvalRegressionGate,
    GatePolicy,
    GateReport,
    GateVerdict,
    SuiteSummary,
    TaskEvalRecord,
)

__version__ = "0.1.0"
__all__ = [
    "EvalRegressionGate",
    "GatePolicy",
    "GateReport",
    "GateVerdict",
    "SuiteSummary",
    "TaskEvalRecord",
]
