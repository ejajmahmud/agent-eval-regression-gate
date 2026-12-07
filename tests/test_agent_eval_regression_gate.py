import contextlib
import io
import json
import os
import tempfile
import unittest
from agent_eval_regression_gate import (
    EvalRegressionGate,
    GatePolicy,
    GateVerdict,
    TaskEvalRecord,
)
from agent_eval_regression_gate.cli import main


class TestAgentEvalRegressionGate(unittest.TestCase):
    def test_improved_candidate_passes_cleanly(self):
        base = [
            TaskEvalRecord("t1", True, 1.0, 300.0, 0.01, 0, "rag"),
            TaskEvalRecord("t2", False, 0.0, 400.0, 0.02, 0, "code"),
        ]
        cand = [
            TaskEvalRecord("t1", True, 1.0, 290.0, 0.01, 0, "rag"),
            TaskEvalRecord("t2", True, 1.0, 380.0, 0.02, 0, "code"),
        ]
        rep = EvalRegressionGate().evaluate(base, cand)
        self.assertEqual(rep.verdict, GateVerdict.PASS)
        self.assertEqual(rep.exit_code, 0)
        self.assertEqual(rep.improvements, ["t2"])
        self.assertEqual(rep.regressions, [])
        self.assertEqual(rep.category_deltas["code"], 1.0)

    def test_blocks_on_accuracy_drop_and_safety_violations(self):
        base = [TaskEvalRecord(f"t{i}", True, 1.0, 200.0, 0.01, 0) for i in range(5)]
        cand = [
            TaskEvalRecord("t0", False, 0.0, 200.0, 0.01, 1),
            TaskEvalRecord("t1", True, 1.0, 200.0, 0.01, 0),
            TaskEvalRecord("t2", True, 1.0, 200.0, 0.01, 0),
            TaskEvalRecord("t3", True, 1.0, 200.0, 0.01, 0),
            TaskEvalRecord("t4", True, 1.0, 200.0, 0.01, 0),
        ]
        rep = EvalRegressionGate().evaluate(base, cand)
        self.assertEqual(rep.verdict, GateVerdict.BLOCK)
        self.assertEqual(rep.exit_code, 2)
        self.assertEqual(rep.regressions, ["t0"])
        self.assertEqual(len(rep.reasons), 2)

    def test_blocks_on_p95_latency_and_cost_spikes(self):
        base = [TaskEvalRecord(f"t{i}", True, 1.0, 100.0, 0.01) for i in range(4)]
        cand = [TaskEvalRecord(f"t{i}", True, 1.0, 200.0, 0.02) for i in range(4)]
        rep = EvalRegressionGate().evaluate(base, cand)
        self.assertEqual(rep.verdict, GateVerdict.BLOCK)
        self.assertAlmostEqual(rep.p95_latency_change_pct, 100.0)
        self.assertAlmostEqual(rep.cost_change_pct, 100.0)

    def test_warn_verdict_and_fail_on_warn_flag(self):
        base = [TaskEvalRecord("t1", True, 1.0, 100.0, 0.01), TaskEvalRecord("t2", False, 0.0, 100.0, 0.01)]
        # Paired flip cancels accuracy delta, triggering a warning
        cand = [TaskEvalRecord("t1", False, 0.0, 100.0, 0.01), TaskEvalRecord("t2", True, 1.0, 100.0, 0.01)]
        rep_soft = EvalRegressionGate(fail_on_warn=False).evaluate(base, cand)
        self.assertEqual(rep_soft.verdict, GateVerdict.WARN)
        self.assertEqual(rep_soft.exit_code, 0)

        rep_strict = EvalRegressionGate(fail_on_warn=True).evaluate(base, cand)
        self.assertEqual(rep_strict.verdict, GateVerdict.WARN)
        self.assertEqual(rep_strict.exit_code, 1)

    def test_markdown_summary_rendering(self):
        base = [TaskEvalRecord("t1", True, 1.0, 100.0, 0.01)]
        cand = [TaskEvalRecord("t1", False, 0.0, 150.0, 0.02, 1)]
        rep = EvalRegressionGate(GatePolicy()).evaluate(base, cand)
        md = rep.to_markdown()
        self.assertIn("BLOCK", md)
        self.assertIn("Blocking Reasons", md)
        self.assertIn("t1", md)

    def test_cli_demo_and_file_inputs(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = main([])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(buf.getvalue())["verdict"], "PASS")

        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f1:
            json.dump([{"task_id": "a", "passed": True, "latency_ms": 100, "cost_usd": 0.01}], f1)
            p1 = f1.name
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f2:
            json.dump([{"task_id": "a", "passed": False, "latency_ms": 100, "cost_usd": 0.01, "safety_violations": 1}], f2)
            p2 = f2.name
        try:
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                rc2 = main(["--baseline", p1, "--candidate", p2])
            self.assertEqual(rc2, 2)
            self.assertEqual(json.loads(buf2.getvalue())["verdict"], "BLOCK")
        finally:
            os.remove(p1)
            os.remove(p2)
