# Copyright (c) 2026-2027 zh
"""内容：顺序训练并离线评估指定的78dog SuperMimic切片赛道任务列表。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.tasks.locomotion.dog78_race.rl.evaluation import evaluate_policy
from tools.eval_dog78_all import TRACK_CHECKPOINTS, _find_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate dog78_race sub-tracks sequentially.")
    parser.add_argument("--tasks", nargs="+", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-envs", type=int, default=2048)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--save-interval", type=int, default=500)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--checkpoint-glob", type=str, default=None)
    parser.add_argument("--warm-from-tag", type=str, default=None)
    parser.add_argument("--warm-iter", type=int, default=1000)
    parser.add_argument("--from-curated", action="store_true", help="Warm-start each task from its best curated checkpoint under checkpoints/dog78_race/.")
    parser.add_argument("--tag", type=str, default="gpu")
    args = parser.parse_args()

    repo_root = _REPO_ROOT
    log_root = repo_root / "logs" / "supermimic" / "dog78_race"
    curated_root = repo_root / "checkpoints" / "dog78_race"
    curated_specs = {task: (cdir, dglob, cname) for task, cdir, dglob, cname in TRACK_CHECKPOINTS}
    shared_checkpoint = args.checkpoint
    if shared_checkpoint is None and args.checkpoint_glob is not None:
        matches = sorted(log_root.glob(args.checkpoint_glob), key=lambda p: p.stat().st_mtime)
        if not matches:
            raise FileNotFoundError(f"No checkpoint matched {args.checkpoint_glob} under {log_root}")
        shared_checkpoint = str(matches[-1])
        print(f"Resolved warm-start checkpoint: {shared_checkpoint}", flush=True)
    summary: list[dict] = []

    for task_id in args.tasks:
        checkpoint = shared_checkpoint
        if args.from_curated:
            if task_id not in curated_specs:
                raise KeyError(f"Unsupported task_id for --from-curated: {task_id}")
            cdir, dglob, cname = curated_specs[task_id]
            ckpt_path = _find_checkpoint(curated_root, log_root, cdir, dglob, cname)
            checkpoint = str(ckpt_path)
            print(f"Resolved curated best checkpoint for {task_id}: {checkpoint}", flush=True)
        elif args.warm_from_tag is not None:
            per_task_glob = f"*_{task_id}_{args.warm_from_tag}/model_{args.warm_iter}.pt"
            matches = sorted(log_root.glob(per_task_glob), key=lambda p: p.stat().st_mtime)
            if not matches:
                raise FileNotFoundError(f"No per-task checkpoint matched {per_task_glob} under {log_root}")
            checkpoint = str(matches[-1])
            print(f"Resolved per-task checkpoint for {task_id}: {checkpoint}", flush=True)
        run_name = f"{task_id}_{args.tag}"
        cmd = [
            sys.executable,
            "-B",
            "scripts/train.py",
            task_id,
            "--device",
            args.device,
            "--num-envs",
            str(args.num_envs),
            "--max-iterations",
            str(args.iterations),
            "--save-interval",
            str(args.save_interval),
            "--run-name",
            run_name,
        ]
        if checkpoint is not None:
            cmd.extend(["--checkpoint", checkpoint])

        print(f"=== TRAINING {task_id} (run={run_name}) ===", flush=True)
        subprocess.run(cmd, cwd=repo_root, check=True)

        run_dirs = sorted(log_root.glob(f"*_{run_name}"), key=lambda p: p.stat().st_mtime)
        if not run_dirs:
            raise FileNotFoundError(f"Missing log directory for *_{run_name}")
        model_files = [
            p for p in run_dirs[-1].glob("model_*.pt") if p.stem.split("_")[-1].isdigit()
        ]
        if not model_files:
            raise FileNotFoundError(f"Missing final checkpoint in {run_dirs[-1]}")
        ckpt = max(model_files, key=lambda p: int(p.stem.split("_")[-1]))

        print(f"=== EVALUATING {task_id} ({ckpt}) ===", flush=True)
        ev = evaluate_policy(task_id, ckpt, device=args.device, num_envs=64, seconds=25.0)
        summary.append(ev)
        print(f"EVAL_RESULT {task_id}: {json.dumps(ev)}", flush=True)

    print("=== BATCH SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
