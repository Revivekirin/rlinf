"""Run or resume audited R2-A group/alpha interventions."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
import traceback

from scripts.research.core.artifacts import create_run, write_json
from scripts.research.experiments.module_rollback import execute
from scripts.research.models.checkpoint import AuditBlocked

ROOT = Path(__file__).resolve().parents[3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--r1", required=True, type=Path)
    parser.add_argument("--checkpoint-root", type=Path, default=Path("/nfs4/jhkim/repos/rlinf/checkpoints"))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--mode", choices=("smoke", "coarse", "full"), default="full")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--max-units", type=int)
    parser.add_argument("--resume", type=Path, help="Existing run directory with immutable completed units")
    parser.add_argument("--evaluation", choices=("open-loop", "closed-loop"), default="open-loop")
    parser.add_argument("--rollout-phase", choices=("smoke", "diagnostic", "independent"), default="smoke")
    parser.add_argument("--r2a", type=Path, help="Sealed full R2-A run")
    parser.add_argument("--r2a-summary", type=Path, help="R2-A summary directory with validation.json")
    parser.add_argument("--smoke-run", type=Path, help="Passing Gate B run required for diagnostics")
    parser.add_argument("--assets", type=Path, help="Installed PLUS assets override")
    parser.add_argument("--diagnostic-run", type=Path, help="Verified Gate C run for independent evaluation")
    parser.add_argument("--config", type=Path, help="Independent case and compute budget configuration")
    parser.add_argument("--engineering", action="store_true", help="Run only the first preregistered paired state")
    parser.add_argument("--gate-c-wall-seconds", type=float, help="Measured Gate C wall time for independent projection")
    args = parser.parse_args()
    closed = args.evaluation == "closed-loop"
    if closed and (args.r2a is None or args.r2a_summary is None):
        parser.error("--evaluation closed-loop requires --r2a and --r2a-summary")
    independent = closed and args.rollout_phase == "independent"
    if independent and not args.diagnostic_run:
        parser.error("--rollout-phase independent requires --diagnostic-run")
    if not independent and any((args.diagnostic_run, args.config, args.engineering, args.gate_c_wall_seconds is not None)):
        parser.error("Independent evaluation options require --rollout-phase independent")
    if args.gate_c_wall_seconds is not None and not 0 < args.gate_c_wall_seconds < float("inf"):
        parser.error("--gate-c-wall-seconds must be positive and finite")
    stage = "R2B" if closed else "R2A"
    if args.max_units is not None and args.max_units <= 0:
        parser.error("--max-units must be positive")
    sys.dont_write_bytecode = True
    if args.resume:
        out = args.resume.resolve()
        if out.parent != ROOT / "outputs/research" / stage or out.name != args.run_id or not (out / "manifest.json").is_file():
            parser.error("--resume must point to the named existing run")
    else:
        out = create_run(ROOT, args.run_id, stage=stage)
    attempts = out / "attempts"
    attempts.mkdir(exist_ok=True)
    run_time = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    try:
        if closed:
            from scripts.research.experiments.closed_loop import execute as closed_loop

            status = closed_loop(ROOT, out, args)
        else:
            status = execute(ROOT, out, args.r1.resolve(), args.mode, args.checkpoint_root.resolve(),
                             args.preflight, args.max_units)
    except (AuditBlocked, FileNotFoundError) as exc:
        status = {"status": "BLOCKED", "reason": str(exc)}
    except Exception as exc:
        status = {"status": "FAIL", "reason": str(exc), "traceback": traceback.format_exc()}
    status["started_utc"] = run_time
    write_json(attempts / (run_time + ".json"), status)
    print(status["status"], out, status.get("reason", ""))
    return {"BLOCKED": 2, "FAIL": 1, "PARTIAL": 2}.get(status["status"], 0)


if __name__ == "__main__":
    raise SystemExit(main())
