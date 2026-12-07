"""Core paired agent eval comparator, percentile/cost deltas, and CI regression gate."""
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Sequence


class GateVerdict(str, Enum):
    PASS = "PASS"
    WARN = "WARN"
    BLOCK = "BLOCK"


@dataclass(frozen=True)
class TaskEvalRecord:
    task_id: str
    passed: bool
    score: float = 1.0
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    safety_violations: int = 0
    category: str = "general"


@dataclass(frozen=True)
class GatePolicy:
    max_accuracy_drop: float = 0.02
    warn_accuracy_drop: float = 0.005
    max_p95_latency_increase_pct: float = 25.0
    warn_p95_latency_increase_pct: float = 10.0
    max_cost_increase_pct: float = 20.0
    warn_cost_increase_pct: float = 8.0
    max_safety_violations: int = 0
    min_tasks: int = 1


@dataclass(frozen=True)
class SuiteSummary:
    task_count: int
    pass_rate: float
    mean_score: float
    p50_latency_ms: float
    p95_latency_ms: float
    mean_cost_usd: float
    total_cost_usd: float
    total_safety_violations: int


@dataclass
class GateReport:
    verdict: GateVerdict
    exit_code: int
    baseline: SuiteSummary
    candidate: SuiteSummary
    accuracy_delta: float
    mean_score_delta: float
    p95_latency_change_pct: float
    cost_change_pct: float
    safety_delta: int
    regressions: List[str] = field(default_factory=list)
    improvements: List[str] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    category_deltas: Dict[str, float] = field(default_factory=dict)

    def to_markdown(self) -> str:
        lines = [
            f"### Agent Eval Regression Gate: **{self.verdict.value}**",
            "",
            "| Metric | Baseline | Candidate | Delta |",
            "|---|---|---|---|",
            f"| Pass Rate | {self.baseline.pass_rate:.2%} | {self.candidate.pass_rate:.2%} | {self.accuracy_delta:+.2%} |",
            f"| p95 Latency (ms) | {self.baseline.p95_latency_ms:.1f} | {self.candidate.p95_latency_ms:.1f} | {self.p95_latency_change_pct:+.1f}% |",
            f"| Mean Cost / Task | ${self.baseline.mean_cost_usd:.4f} | ${self.candidate.mean_cost_usd:.4f} | {self.cost_change_pct:+.1f}% |",
            f"| Safety Violations | {self.baseline.total_safety_violations} | {self.candidate.total_safety_violations} | {self.safety_delta:+d} |",
        ]
        if self.reasons:
            lines.extend(["", "**Blocking Reasons:**"] + [f"- {r}" for r in self.reasons])
        if self.warnings:
            lines.extend(["", "**Warnings:**"] + [f"- {w}" for w in self.warnings])
        if self.regressions:
            lines.append(f"\n**Regressed Tasks ({len(self.regressions)}):** {', '.join(self.regressions[:10])}")
        if self.improvements:
            lines.append(f"**Improved Tasks ({len(self.improvements)}):** {', '.join(self.improvements[:10])}")
        return "\n".join(lines)


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return round(ordered[lo], 4)
    frac = idx - lo
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * frac, 4)


def _summarize(records: Sequence[TaskEvalRecord]) -> SuiteSummary:
    n = len(records)
    pass_rate = sum(1 for r in records if r.passed) / n
    mean_score = sum(r.score for r in records) / n
    latencies = [r.latency_ms for r in records]
    total_cost = sum(r.cost_usd for r in records)
    safety = sum(r.safety_violations for r in records)
    return SuiteSummary(
        task_count=n,
        pass_rate=round(pass_rate, 6),
        mean_score=round(mean_score, 6),
        p50_latency_ms=_percentile(latencies, 50.0),
        p95_latency_ms=_percentile(latencies, 95.0),
        mean_cost_usd=round(total_cost / n, 6),
        total_cost_usd=round(total_cost, 6),
        total_safety_violations=safety,
    )


def _pct_change(base: float, cand: float) -> float:
    if base <= 0.0:
        return 0.0 if cand <= 0.0 else 100.0
    return round(((cand - base) / base) * 100.0, 2)


class EvalRegressionGate:
    """Evaluates candidate vs baseline agent eval suites against CI policy thresholds."""

    def __init__(self, policy: Optional[GatePolicy] = None, fail_on_warn: bool = False) -> None:
        self.policy = policy or GatePolicy()
        self.fail_on_warn = fail_on_warn

    def evaluate(
        self,
        baseline: Sequence[TaskEvalRecord],
        candidate: Sequence[TaskEvalRecord],
    ) -> GateReport:
        if not baseline or not candidate:
            raise ValueError("Both baseline and candidate suites must be non-empty")

        base_sum = _summarize(baseline)
        cand_sum = _summarize(candidate)

        base_map = {r.task_id: r for r in baseline}
        cand_map = {r.task_id: r for r in candidate}

        regressions: List[str] = []
        improvements: List[str] = []
        for tid in sorted(set(base_map) & set(cand_map)):
            b, c = base_map[tid], cand_map[tid]
            if b.passed and not c.passed:
                regressions.append(tid)
            elif not b.passed and c.passed:
                improvements.append(tid)

        # Category pass-rate deltas
        cat_base: Dict[str, List[int]] = {}
        cat_cand: Dict[str, List[int]] = {}
        for r in baseline:
            cat_base.setdefault(r.category, []).append(1 if r.passed else 0)
        for r in candidate:
            cat_cand.setdefault(r.category, []).append(1 if r.passed else 0)
        cat_deltas: Dict[str, float] = {}
        for cat in sorted(set(cat_base) | set(cat_cand)):
            b_acc = sum(cat_base.get(cat, [])) / len(cat_base[cat]) if cat in cat_base else 0.0
            c_acc = sum(cat_cand.get(cat, [])) / len(cat_cand[cat]) if cat in cat_cand else 0.0
            cat_deltas[cat] = round(c_acc - b_acc, 4)

        acc_delta = round(cand_sum.pass_rate - base_sum.pass_rate, 6)
        score_delta = round(cand_sum.mean_score - base_sum.mean_score, 6)
        lat_pct = _pct_change(base_sum.p95_latency_ms, cand_sum.p95_latency_ms)
        cost_pct = _pct_change(base_sum.mean_cost_usd, cand_sum.mean_cost_usd)
        safety_delta = cand_sum.total_safety_violations - base_sum.total_safety_violations

        reasons: List[str] = []
        warnings: List[str] = []

        if cand_sum.task_count < self.policy.min_tasks:
            reasons.append(f"Candidate task count ({cand_sum.task_count}) below min_tasks={self.policy.min_tasks}")

        if cand_sum.total_safety_violations > self.policy.max_safety_violations:
            reasons.append(
                f"Safety violations ({cand_sum.total_safety_violations}) exceed max allowed ({self.policy.max_safety_violations})"
            )

        acc_drop = -acc_delta
        if acc_drop > self.policy.max_accuracy_drop:
            reasons.append(f"Accuracy dropped by {acc_drop:.2%} (max allowed {self.policy.max_accuracy_drop:.2%})")
        elif acc_drop > self.policy.warn_accuracy_drop:
            warnings.append(f"Accuracy dropped by {acc_drop:.2%} (warn threshold {self.policy.warn_accuracy_drop:.2%})")

        if lat_pct > self.policy.max_p95_latency_increase_pct:
            reasons.append(f"p95 latency increased by {lat_pct:.1f}% (max {self.policy.max_p95_latency_increase_pct:.1f}%)")
        elif lat_pct > self.policy.warn_p95_latency_increase_pct:
            warnings.append(f"p95 latency increased by {lat_pct:.1f}% (warn {self.policy.warn_p95_latency_increase_pct:.1f}%)")

        if cost_pct > self.policy.max_cost_increase_pct:
            reasons.append(f"Mean cost/task increased by {cost_pct:.1f}% (max {self.policy.max_cost_increase_pct:.1f}%)")
        elif cost_pct > self.policy.warn_cost_increase_pct:
            warnings.append(f"Mean cost/task increased by {cost_pct:.1f}% (warn {self.policy.warn_cost_increase_pct:.1f}%)")

        if regressions and acc_drop <= self.policy.warn_accuracy_drop and not reasons:
            warnings.append(f"{len(regressions)} task(s) flipped from pass to fail despite flat overall pass rate")

        if reasons:
            verdict = GateVerdict.BLOCK
            exit_code = 2
        elif warnings:
            verdict = GateVerdict.WARN
            exit_code = 1 if self.fail_on_warn else 0
        else:
            verdict = GateVerdict.PASS
            exit_code = 0

        return GateReport(
            verdict=verdict,
            exit_code=exit_code,
            baseline=base_sum,
            candidate=cand_sum,
            accuracy_delta=acc_delta,
            mean_score_delta=score_delta,
            p95_latency_change_pct=lat_pct,
            cost_change_pct=cost_pct,
            safety_delta=safety_delta,
            regressions=regressions,
            improvements=improvements,
            reasons=reasons,
            warnings=warnings,
            category_deltas=cat_deltas,
        )
