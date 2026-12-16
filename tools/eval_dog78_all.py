# Copyright (c) 2026-2027 zh
"""
内容：
    统一离线评估78dog在27rc-dog-race各切片赛道上的严格版SuperMimic策略，
    并为各单赛道录制“跟拍视角、无调试球、单趟连贯不瞬移”的演示录像。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.runtime import configure_dependency_warnings

configure_dependency_warnings()

from src.tasks.locomotion.dog78_race.rl.evaluation import evaluate_policy
from src.tasks.locomotion.dog78_race.rl.playback import make_playback_env

TRACK_CHECKPOINTS: tuple[tuple[str, str, str, str], ...] = (
    ("Dog78-Race-BalanceBeam", "01_balance_beam_v10", "*Dog78-Race-BalanceBeam_ft_v7_gpu1", "model_1500.pt"),
    ("Dog78-Race-HighWall", "02_high_wall_v8", "*Dog78-Race-HighWall_ft_v4_gpu2", "model_1500.pt"),
    ("Dog78-Race-SteppingStones", "03_stepping_stones_v9", "*Dog78-Race-SteppingStones_ft_v2_gpu1", "model_2500.pt"),
    ("Dog78-Race-ClearanceFrame", "04_clearance_frame_v11", "*Dog78-Race-ClearanceFrame_ft_v4_gpu2", "model_1500.pt"),
    ("Dog78-Race-GapAssembly", "05_gap_assembly_v6", "*Dog78-Race-GapAssembly_ft_v4_gpu2", "model_1500.pt"),
    ("Dog78-Race-TireArray", "06_tire_array_v6", "*Dog78-Race-TireArray_ft_v2_gpu2", "model_2500.pt"),
    ("Dog78-Race-BrickBarkPit", "07_brick_bark_pit_v6", "*Dog78-Race-BrickBarkPit_ft_v2_gpu2b", "model_2500.pt"),
)


def _find_checkpoint(curated_root: Path, log_root: Path, curated_dir: str, dir_glob: str, ckpt_name: str) -> Path:
    curated = curated_root / curated_dir / ckpt_name
    if curated.is_file():
        return curated
    matches = sorted(p / ckpt_name for p in log_root.glob(dir_glob) if (p / ckpt_name).is_file())
    if not matches:
        raise FileNotFoundError(
            f"No checkpoint found at {curated} or matching {dir_glob}/{ckpt_name} under {log_root}"
        )
    return matches[-1]


def _record_single_run_video(task_id: str, checkpoint: Path, device: str, max_frames: int) -> Path:
    video_dir = checkpoint.parent / "videos" / "play"
    for attempt in range(5):
        env, policy = make_playback_env(
            task_id,
            checkpoint_file=checkpoint,
            device=device,
            num_envs=1,
            video=True,
            video_length=max_frames,
            video_height=540,
            video_width=960,
            no_terminations=True,
            show_heightmap=False,
        )
        succeeded = False
        try:
            if video_dir.exists():
                for old in video_dir.glob("*.mp4"):
                    old.unlink()
            obs = env.reset()
            post_event_left = None
            for _ in range(max_frames):
                obs, _, _, _, info = env.step(policy(obs))
                final = info["final_state"]
                task = env.adapter.task
                if post_event_left is None:
                    if bool(task.goal_reached(final)[0].item()):
                        succeeded = True
                        post_event_left = 20
                    elif bool(task.hard_termination(final)[0].item()):
                        post_event_left = 15
                else:
                    post_event_left -= 1
                    if post_event_left <= 0:
                        break
        finally:
            env.close()
        if succeeded or attempt == 4:
            print(f"VIDEO_ATTEMPT task={task_id} attempt={attempt + 1} succeeded={succeeded}", flush=True)
            break
    mp4s = sorted(video_dir.glob("*.mp4"))
    if not mp4s:
        raise RuntimeError(f"VideoRecorder did not produce mp4 in {video_dir}")
    return mp4s[-1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--seconds", type=float, default=15.0)
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--record-videos", action="store_true")
    parser.add_argument("--checkpoint-root", type=Path, default=Path("checkpoints/dog78_race"))
    parser.add_argument("--video-length", type=int, default=450)
    args = parser.parse_args()

    curated_root = args.checkpoint_root.resolve()
    log_root = Path("logs/supermimic/dog78_race").resolve()
    target_set = set(args.tasks) if args.tasks else None
    results = []
    videos = {}
    for task_id, curated_dir, dir_glob, ckpt_name in TRACK_CHECKPOINTS:
        if target_set is not None and task_id not in target_set:
            continue
        ckpt = _find_checkpoint(curated_root, log_root, curated_dir, dir_glob, ckpt_name)
        if not args.skip_eval:
            res = evaluate_policy(task_id, ckpt, device=args.device, num_envs=args.num_envs, seconds=args.seconds)
            results.append(res)
            print(f"SPECIALIST {task_id}: {json.dumps(res, ensure_ascii=False)}", flush=True)
        if args.record_videos:
            mp4 = _record_single_run_video(task_id, ckpt, args.device, args.video_length)
            videos[task_id] = str(mp4)
            print(f"VIDEO {task_id}: {mp4}", flush=True)

    summary = {"specialists": results, "videos": videos}
    print("=== FULL EVAL SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
