"""CLI for Agent Eval Regression Gate."""
import argparse
import json
from typing import List, Optional
from .core import EvalRegressionGate, GatePolicy, TaskEvalRecord


def _load_records(path: str) -> List[TaskEvalRecord]:
    with open(path, "r", encoding="utf-8") as fh:
        return [TaskEvalRecord(**item) for item in json.load(fh)]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Compare candidate vs baseline agent eval suites for CI gating")
    parser.add_argument("--baseline", help="JSON path to baseline eval records")
    parser.add_argument("--candidate", help="JSON path to candidate eval records")
    parser.add_argument("--max-acc-drop", type=float, default=0.02)
    parser.add_argument("--max-p95-pct", type=float, default=25.0)
    parser.add_argument("--max-cost-pct", type=float, default=20.0)
    parser.add_argument("--fail-on-warn", action="store_true")
    parser.add_argument("--markdown", action="store_true", help="Print PR-ready Markdown report")
    args = parser.parse_args(argv)

    if args.baseline and args.candidate:
        base = _load_records(args.baseline)
        cand = _load_records(args.candidate)
    else:
        base = [
            TaskEvalRecord("t1", True, 1.0, 320.0, 0.012, 0, "coding"),
            TaskEvalRecord("t2", True, 1.0, 410.0, 0.015, 0, "rag"),
            TaskEvalRecord("t3", False, 0.2, 500.0, 0.018, 0, "tools"),
        ]
        cand = [
            TaskEvalRecord("t1", True, 1.0, 310.0, 0.011, 0, "coding"),
            TaskEvalRecord("t2", True, 1.0, 420.0, 0.015, 0, "rag"),
            TaskEvalRecord("t3", True, 0.9, 460.0, 0.016, 0, "tools"),
        ]

    policy = GatePolicy(
        max_accuracy_drop=args.max_acc_drop,
        max_p95_latency_increase_pct=args.max_p95_pct,
        max_cost_increase_pct=args.max_cost_pct,
    )
    report = EvalRegressionGate(policy=policy, fail_on_warn=args.fail_on_warn).evaluate(base, cand)
    if args.markdown:
        print(report.to_markdown())
    else:
        print(json.dumps({
            "verdict": report.verdict.value,
            "exitCode": report.exit_code,
            "accuracyDelta": report.accuracy_delta,
            "p95LatencyChangePct": report.p95_latency_change_pct,
            "costChangePct": report.cost_change_pct,
            "safetyDelta": report.safety_delta,
            "regressions": report.regressions,
            "improvements": report.improvements,
            "reasons": report.reasons,
            "warnings": report.warnings,
        }, indent=2))
    return report.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
