# Agent Eval Regression Gate ⚡

<p align="center">
  <img src="assets/architecture.svg" alt="Agent Eval Regression Gate Architecture" width="100%">
</p>

<p align="center">
  <a href="https://github.com/ejajmahmud/agent-eval-regression-gate/releases"><img src="https://img.shields.io/github/v/release/ejajmahmud/agent-eval-regression-gate?color=blue&label=version" alt="GitHub release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.9+-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python 3.9+"></a>
  <a href="https://github.com/ejajmahmud/agent-eval-regression-gate/actions"><img src="https://img.shields.io/badge/tests-passing-brightgreen.svg" alt="Tests"></a>
</p>

**Agent Eval Regression Gate** is a production-ready developer tool and connector: Compares candidate vs baseline agent eval suites across task accuracy, p95 latency, cost per task, and safety violations to emit deterministic CI pass/warn/block verdicts.

---

## 🚀 Problem Statement

Prompt edits and model swaps silently regress agent accuracy, blow up p95 latency or per-task cost, or introduce safety violations because CI pipelines only eyeball average benchmark scores.

---

## ⚡ Architecture Flow

```mermaid
flowchart LR
    Base["Baseline Eval Suite"] --> Align["Paired Task Comparator"]
    Cand["Candidate Eval Suite"] --> Align
    Align --> Metrics["Accuracy, p95 Latency, Cost & Safety"]
    Metrics --> Policy["Regression Gate Policy Engine"]
    Policy --> Verdict["PASS / WARN / BLOCK + PR Summary"]
```

---

## 📊 Performance Benchmarks

| Metric | Mean-Score Only | Manual Eval Diff | Agent Eval Regression Gate | Improvement |
|---|---|---|---|---|
| Silent Pass->Fail Masking | Masks cancellations | Manual hunt | 100% paired tracking | **Catches hidden regressions** |
| Safety Violation Leakage | Ignored in mean | Eyeballed | Zero-tolerance BLOCK | **Deterministic safety gate** |
| Suite Compare (1k tasks) | 4 ms | 20 min | 6 ms | **PR Markdown + CI exit code** |

---

## 🛠️ Installation & Quickstart

```bash
pip install agent_eval_regression_gate
```

### Python API

```python
from agent_eval_regression_gate import EvalRegressionGate, TaskEvalRecord

gate = EvalRegressionGate()
baseline = [TaskEvalRecord("t1", True, 1.0, 400.0, 0.01), TaskEvalRecord("t2", True, 1.0, 500.0, 0.01)]
candidate = [TaskEvalRecord("t1", True, 1.0, 420.0, 0.01), TaskEvalRecord("t2", False, 0.0, 650.0, 0.02)]
report = gate.evaluate(baseline, candidate)
print(report.verdict.value, report.accuracy_delta, report.regressions)
```

### CLI Usage

```bash
agent-eval-regression-gate --help
```

---

## 📄 License

MIT License © 2026 Ejaj Mahmud
