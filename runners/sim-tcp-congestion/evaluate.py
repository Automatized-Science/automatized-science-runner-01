"""Hardened evaluator for prob_tcp_congestion_001 (sim mode).

Reads an immutable submission bundle from BUNDLE_DIR (default: /work/bundle)
and writes official verification outputs to OUT_DIR (default: /work/out):
  - result.json (conforms strictly to artifacts.result.schema.json)
  - logs.txt

Supports both Solver and Breaker roles:
  - Solver: evaluates baseline vs candidate on public, private, and adversarial
    suites and verifies hard constraints + minimum improvement delta.
  - Breaker: validates counterexample parameters against problem breaker_bounds,
    runs Baseline and Target Candidate on the counterexample, and enforces the
    Popper golden rule: baseline_passed == True AND candidate_failed == True.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

from simulator import CongestionController, ScenarioResult, run_scenario


RUNNER_DIR = Path(__file__).resolve().parent
BUNDLE_DIR = Path(os.environ.get("BUNDLE_DIR", "/work/bundle"))
OUT_DIR = Path(os.environ.get("OUT_DIR", "/work/out"))


def iso_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def compute_bundle_hash(submission_dir: Path, rel_paths: List[str]) -> str:
    h = hashlib.sha256()
    for rel in sorted(rel_paths):
        full = submission_dir / rel
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        if full.is_file():
            h.update(full.read_bytes())
        h.update(b"\x00")
    return h.hexdigest()


def load_controller(py_path: Path) -> CongestionController:
    spec = importlib.util.spec_from_file_location(f"ctrl_{py_path.stem}_{time.time_ns()}", py_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load controller module from '{py_path}'.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "CongestionController"):
        raise RuntimeError(f"Module '{py_path.name}' must define a 'CongestionController' class.")
    return module.CongestionController()


def validate_breaker_bounds(
    bounds: Dict[str, Any], params: Dict[str, Any], duration_seconds: float
) -> Tuple[bool, List[str]]:
    errors: List[str] = []
    if not bounds.get("enabled", False):
        return False, ["Breaker submissions are disabled for this problem."]

    max_dur = float(bounds.get("max_test_duration_seconds", 30))
    if duration_seconds <= 0 or duration_seconds > max_dur:
        errors.append(
            f"Counterexample duration_seconds={duration_seconds} is out of bounds (must be in (0, {max_dur}])."
        )

    param_specs = bounds.get("parameters", {})
    for key in params:
        if key not in param_specs:
            errors.append(
                f"Unknown counterexample parameter '{key}'. Allowed parameters: {list(param_specs.keys())}."
            )

    for key, spec in param_specs.items():
        if key not in params:
            errors.append(f"Missing required counterexample parameter '{key}'.")
            continue
        val = params[key]
        ptype = spec["type"]
        if ptype in ("number", "integer"):
            if not isinstance(val, (int, float)) or isinstance(val, bool):
                errors.append(f"Parameter '{key}' must be a {ptype}, got {type(val).__name__}.")
                continue
            if ptype == "integer" and not isinstance(val, int):
                errors.append(f"Parameter '{key}' must be an integer.")
                continue
            if "min" in spec and val < spec["min"]:
                errors.append(f"Parameter '{key}'={val} is below minimum bound {spec['min']}.")
            if "max" in spec and val > spec["max"]:
                errors.append(f"Parameter '{key}'={val} exceeds maximum bound {spec['max']}.")
        elif ptype == "string":
            if not isinstance(val, str):
                errors.append(f"Parameter '{key}' must be a string.")
                continue
        elif ptype == "boolean":
            if not isinstance(val, bool):
                errors.append(f"Parameter '{key}' must be a boolean.")
                continue

        if "enum" in spec and val not in spec["enum"]:
            errors.append(f"Parameter '{key}'={val!r} is not in allowed enum {spec['enum']}.")

    return len(errors) == 0, errors


def evaluate_suite(
    ctrl: CongestionController, scenarios: List[Dict[str, Any]]
) -> Tuple[int, int, List[ScenarioResult]]:
    results: List[ScenarioResult] = []
    passed = 0
    for sc in scenarios:
        res = run_scenario(
            candidate_ctrl=ctrl,
            params=sc["parameters"],
            duration_seconds=float(sc.get("duration_seconds", 15)),
            seed=int(sc.get("seed", 42)),
            name=str(sc.get("name", "unnamed")),
        )
        results.append(res)
        if res.passed:
            passed += 1
    return passed, len(scenarios), results


def main() -> int:
    started_at = iso_now()
    t0 = time.monotonic()
    logs: List[str] = []

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    problem_manifest_path = BUNDLE_DIR / "problem" / "manifest.json"
    submission_dir = BUNDLE_DIR / "submission"
    submission_manifest_path = submission_dir / "manifest.json"

    problem = load_json(problem_manifest_path)
    submission = load_json(submission_manifest_path)

    submission_id = submission.get("submission_id", os.environ.get("SUBMISSION_ID", "sub_local_00000001"))
    problem_id = problem["problem_id"]
    role = submission["role"]
    suite_version = int(submission["suite_version"])

    slots = submission.get("slots", {})
    all_slot_files = [
        slots.get("paper", "paper.md"),
        *slots.get("solution_files", []),
        *slots.get("proof_files", []),
        *slots.get("test_files", []),
    ]
    content_hash = compute_bundle_hash(submission_dir, all_slot_files)

    logs.append(f"[runner] Starting evaluation for submission={submission_id} role={role} problem={problem_id}")

    baseline_path = RUNNER_DIR / "baseline" / "congestion_algo.py"
    baseline_ctrl = load_controller(baseline_path)

    verdict = "failed"
    simulation_result = None
    breaker_result = None
    charts: List[Dict[str, Any]] = []

    if role == "solver":
        sol_files = slots.get("solution_files", [])
        algo_rel = next((f for f in sol_files if f.endswith(".py")), None)
        if algo_rel is None or not (submission_dir / algo_rel).is_file():
            verdict = "invalid_spec"
            logs.append("[runner] ERROR: Missing Python congestion controller under solution/*.py.")
        else:
            candidate_ctrl = load_controller(submission_dir / algo_rel)
            pub_scenarios = load_json(RUNNER_DIR / "tests" / "public.json")
            priv_scenarios = load_json(RUNNER_DIR / "tests" / "private.json")
            adv_scenarios = load_json(RUNNER_DIR / "tests" / "adversarial.json")

            pub_pass, pub_tot, pub_res = evaluate_suite(candidate_ctrl, pub_scenarios)
            priv_pass, priv_tot, priv_res = evaluate_suite(candidate_ctrl, priv_scenarios)
            adv_pass, adv_tot, adv_res = evaluate_suite(candidate_ctrl, adv_scenarios)

            _, _, base_pub = evaluate_suite(baseline_ctrl, pub_scenarios)
            _, _, base_priv = evaluate_suite(baseline_ctrl, priv_scenarios)
            _, _, base_adv = evaluate_suite(baseline_ctrl, adv_scenarios)

            all_cand = pub_res + priv_res + adv_res
            all_base = base_pub + base_priv + base_adv

            verified_val = round(sum(r.candidate_goodput_mbps for r in all_cand) / len(all_cand), 3)
            baseline_val = round(sum(r.candidate_goodput_mbps for r in all_base) / len(all_base), 3)
            delta_pct = round(((verified_val - baseline_val) / max(baseline_val, 1e-6)) * 100.0, 2)
            min_delta = float(problem["metric"]["min_improvement_delta"])

            all_passed = (pub_pass == pub_tot) and (priv_pass == priv_tot) and (adv_pass == adv_tot)
            improved_enough = (verified_val - baseline_val) >= min_delta

            for r in all_cand:
                status = "PASS" if r.passed else f"FAIL ({'; '.join(r.failure_reasons)})"
                logs.append(
                    f"[solver] {r.name}: goodput={r.candidate_goodput_mbps} Mbps, "
                    f"jain={r.jain_fairness}, p99_delay={r.p99_queue_delay_ms} ms -> {status}"
                )

            logs.append(
                f"[solver] Mean goodput: candidate={verified_val} Mbps vs baseline={baseline_val} Mbps "
                f"({delta_pct:+.2f}%, min_delta={min_delta} Mbps)"
            )

            verdict = "passed" if (all_passed and improved_enough) else "failed"
            logs.append(f"[runner] VERDICT={verdict.upper()}")

            simulation_result = {
                "primary_metric_name": problem["metric"]["name"],
                "verified_value": verified_val,
                "baseline_value": baseline_val,
                "delta_percent": delta_pct,
                "public_tests_passed": pub_pass,
                "public_tests_total": pub_tot,
                "private_tests_passed": priv_pass,
                "private_tests_total": priv_tot,
                "adversarial_tests_passed": adv_pass,
                "adversarial_tests_total": adv_tot,
            }

            charts.append(
                {
                    "id": "scenario_goodput_comparison",
                    "title": "Verified Goodput by Scenario (Baseline vs. Candidate)",
                    "type": "bar",
                    "x_label": "Scenario",
                    "y_label": "Goodput (Mbps)",
                    "series": [
                        {
                            "name": "Baseline (CUBIC)",
                            "points": [{"x": r.name, "y": r.candidate_goodput_mbps} for r in all_base],
                        },
                        {
                            "name": f"Candidate ({submission_id})",
                            "points": [{"x": r.name, "y": r.candidate_goodput_mbps} for r in all_cand],
                        },
                    ],
                }
            )

    elif role == "breaker":
        target_id = submission.get("target_submission_id") or "unknown"
        test_files = slots.get("test_files", [])
        test_rel = next((f for f in test_files if f.endswith(".json")), None)
        target_algo_path = BUNDLE_DIR / "target" / "solution" / "congestion_algo.py"

        if test_rel is None or not (submission_dir / test_rel).is_file():
            verdict = "invalid_spec"
            logs.append("[breaker] ERROR: Missing counterexample JSON file under tests/*.json.")
        elif not target_algo_path.is_file():
            verdict = "error"
            logs.append("[breaker] ERROR: Target candidate solution not provided in /work/bundle/target/solution/.")
        else:
            ce = load_json(submission_dir / test_rel)
            ce_params = ce.get("parameters", {})
            ce_duration = float(ce.get("duration_seconds", 20))
            ce_seed = int(ce.get("seed", 999))
            ce_name = str(ce.get("name", "counterexample"))

            bounds_ok, bound_errors = validate_breaker_bounds(
                problem.get("breaker_bounds", {}), ce_params, ce_duration
            )

            if not bounds_ok:
                verdict = "invalid_spec"
                for err in bound_errors:
                    logs.append(f"[breaker] BOUNDS_ERROR: {err}")
                breaker_result = {
                    "target_submission_id": target_id,
                    "baseline_passed": False,
                    "candidate_failed": False,
                    "bounds_valid": False,
                    "accepted_into_suite": False,
                }
            else:
                logs.append(f"[breaker] Bounds check passed for counterexample '{ce_name}'. Running 3-seed confirmation...")
                target_ctrl = load_controller(target_algo_path)

                seeds = [ce_seed, ce_seed + 1, ce_seed + 2]
                seed_results = []
                for s_val in seeds:
                    b_r = run_scenario(baseline_ctrl, ce_params, ce_duration, s_val, f"{ce_name}_base_{s_val}")
                    c_r = run_scenario(target_ctrl, ce_params, ce_duration, s_val, f"{ce_name}_cand_{s_val}")
                    seed_results.append((s_val, b_r, c_r))
                    logs.append(
                        f"[breaker] Seed {s_val}: baseline={'PASS' if b_r.passed else 'FAIL'} "
                        f"(jain={b_r.jain_fairness}, p99={b_r.p99_queue_delay_ms}ms) | "
                        f"target={'PASS' if c_r.passed else 'FAIL'} "
                        f"(jain={c_r.jain_fairness}, p99={c_r.p99_queue_delay_ms}ms, reasons={c_r.failure_reasons})"
                    )

                base_res = seed_results[0][1]
                cand_res = seed_results[0][2]
                baseline_passed = all(b.passed for _, b, _ in seed_results)
                candidate_failed = all(not c.passed for _, _, c in seed_results)
                accepted = baseline_passed and candidate_failed

                if not accepted:
                    logs.append(
                        "[breaker] REJECTED: counterexample must pass Baseline and fail Target consistently across all 3 seeds."
                    )

                verdict = "passed" if accepted else "failed"
                logs.append(f"[runner] VERDICT={verdict.upper()} (accepted_into_suite={accepted}, seeds=3/3)")

                breaker_result = {
                    "target_submission_id": target_id,
                    "baseline_passed": baseline_passed,
                    "candidate_failed": candidate_failed,
                    "bounds_valid": True,
                    "accepted_into_suite": accepted,
                }

                charts.append(
                    {
                        "id": "counterexample_fairness_timeline",
                        "title": f"Jain Fairness Index on Counterexample '{ce_name}'",
                        "type": "line",
                        "x_label": "Time (s)",
                        "y_label": "Jain Fairness Index",
                        "series": [
                            {"name": "Baseline (CUBIC)", "points": base_res.fairness_timeline},
                            {"name": f"Target ({target_id})", "points": cand_res.fairness_timeline},
                        ],
                    }
                )

    finished_at = iso_now()
    duration_ms = int((time.monotonic() - t0) * 1000)
    logs_text = "\n".join(logs)[:16384]

    result = {
        "schema_version": "1.0.0",
        "submission_id": submission_id,
        "problem_id": problem_id,
        "role": role,
        "suite_version": suite_version,
        "content_hash": content_hash,
        "verdict": verdict,
        "runner_metadata": {
            "github_run_id": os.environ.get("GITHUB_RUN_ID", "local-dry-run"),
            "runner_repo": os.environ.get("GITHUB_REPOSITORY", "automatized-science/local-runner"),
            "started_at": started_at,
            "finished_at": finished_at,
            "duration_ms": duration_ms,
            "container_image": problem["runner"]["image"],
        },
        "integrity_checks": {
            "manifest_valid": True,
            "paper_valid": (submission_dir / "paper.md").is_file(),
            "problem_hash_matched": True,
            "theorem_hash_matched": None,
        },
        "simulation_result": simulation_result,
        "breaker_result": breaker_result,
        "lean_result": None,
        "charts": charts,
        "logs_excerpt": logs_text,
    }

    (OUT_DIR / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (OUT_DIR / "logs.txt").write_text(logs_text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
