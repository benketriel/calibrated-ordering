#!/usr/bin/env python3
"""Common launcher for CALOR and C-TeC's robotics comparison methods."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

UPSTREAM_COMMIT = "8775bc032cc67f5f72a60060472b4b1f0c01fcd9"
METHOD_SCRIPTS = {"calor": "calor.py", "ctec": "ctec.py", "rnd": "rnd.py", "icm": "icm.py", "apt": "apt.py"}


def parse_number(value: str):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return value
    return int(number) if number.is_integer() else number


def convert_csv(results_dir: Path, metadata: dict) -> None:
    csv_path = results_dir / "logs.csv"
    if not csv_path.is_file():
        raise RuntimeError(f"upstream trainer finished without {csv_path}")
    rows = []
    with csv_path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            rows.append({key: parse_number(value) for key, value in row.items() if value != ""})
    if not rows:
        raise RuntimeError(f"upstream trainer wrote no evaluation rows to {csv_path}")
    with (results_dir / "metrics.jsonl").open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row) + "\n")
    final_steps = rows[-1].get("training_steps", 0)
    if isinstance(final_steps, (int, float)) and final_steps >= metadata["total_timesteps"]:
        summary = {**metadata, "final_metrics": rows[-1]}
        (results_dir / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--robotics_method", choices=(*METHOD_SCRIPTS, "random"), required=True)
    parser.add_argument(
        "--robotics_env",
        choices=("ant_hardest_maze", "humanoid_u_maze", "arm_binpick_hard"),
        required=True,
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--method", required=True, help="paper-run name supplied by run_experiment.py")
    parser.add_argument("--wandb_name", required=True)
    parser.add_argument("--results_dir", required=True)
    parser.add_argument("--total_timesteps", type=int, required=True)
    parser.add_argument("--num_envs", type=int, default=1024)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--num_steps", type=int, default=62)
    parser.add_argument("--num_repeats", type=int, default=1)
    parser.add_argument("--use_wandb", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--num_evals", type=int, default=2000)
    parser.add_argument("--dry_run", action="store_true", help="print the resolved upstream command and exit")
    args = parser.parse_args()
    if args.num_repeats != 1:
        parser.error("the reference SAC scaffold supports one repeat per process")

    root = Path(__file__).resolve().parents[1]
    source = root / ".robotics" / "c-tec" / "ctec_robotics"
    if not source.is_dir():
        raise SystemExit("Pinned C-TeC source is missing. Run `python3.10 robotics/setup_robotics.py` first.")

    results_dir = Path(args.results_dir).resolve()
    results_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["CTEC_RESULTS_DIR"] = str(results_dir)
    env["MUJOCO_GL"] = env.get("MUJOCO_GL", "osmesa")
    env["PYTHONPATH"] = os.pathsep.join([str(root / "robotics"), str(source), env.get("PYTHONPATH", "")]).rstrip(
        os.pathsep
    )

    if args.robotics_method == "random":
        # The random control has no separate policy-evaluation rollout: this
        # value only controls how often its cumulative all-training-state
        # coverage is written.  Keep existing Ant/Humanoid logging unchanged,
        # while using the coarser Arm Binpick graph requested for new runs.
        random_num_evals = (
            200 if args.robotics_env == "arm_binpick_hard" and args.num_evals == 2000 else args.num_evals
        )
        command = [
            sys.executable,
            str(root / "robotics" / "random_policy.py"),
            f"--env_name={args.robotics_env}",
            f"--seed={args.seed}",
            f"--num_timesteps={args.total_timesteps}",
            f"--num_envs={args.num_envs}",
            f"--unroll_length={args.num_steps}",
            f"--num_evals={random_num_evals}",
            f"--results_dir={results_dir}",
            f"--run_name={args.wandb_name}",
        ]
        if args.use_wandb:
            command.append("--track")
    else:
        # CALOR retains one final policy for playback. Baselines do not need
        # checkpoints for these evaluation-only comparison runs.
        checkpoint_flag = "--checkpoint" if args.robotics_method == "calor" else "--no-checkpoint"
        command = [
            sys.executable,
            str(source / METHOD_SCRIPTS[args.robotics_method]),
            f"--env_name={args.robotics_env}",
            f"--seed={args.seed}",
            f"--num_timesteps={args.total_timesteps}",
            f"--num_envs={args.num_envs}",
            f"--batch_size={args.batch_size}",
            "--num_epochs=1000",
            f"--num_evals={args.num_evals}",
            "--num_eval_envs=128",
            "--episode_length=1000",
            f"--unroll_length={args.num_steps}",
            "--multiplier_num_sgd_steps=1",
            "--actor_lr=0.0003",
            "--critic_lr=0.0003",
            "--alpha_lr=0.0003",
            "--agent_number_hiddens=2",
            "--agent_hidden_dim=256",
            "--discounting=0.99",
            "--action_repeat=1",
            "--max_replay_size=10000",
            "--min_replay_size=1000",
            "--no-use_dense_reward",
            "--no-include_goal_in_obs",
            "--use_complete_future_state",
            "--no-render_agent",
            checkpoint_flag,
            f"--run_name_suffix={args.method}",
            f"--exp_name={args.wandb_name}",
            "--wandb_project_name=calor-robotics",
        ]
        if args.use_wandb:
            command.append("--track")
        method_flags = {
            "calor": [
                "--calor_codec_lr=0.0001",
                "--calor_predictor_lr=0.0002",
                "--calor_latent_size=32",
                "--calor_layer_size=256",
                "--calor_num_layers=4",
                "--calor_pareto_shape=2.0",
                "--calor_calibration_loss_weight=0.01",
                "--calor_ordering_loss_weight=1.0",
                "--calor_episode_length_ordering_loss_weight=0.0",
            ],
            "ctec": [
                "--contrastive_hidden_dim=1024",
                "--contrastive_number_hiddens=2",
                "--repr_dim=64",
                "--energy_fn=l1",
                "--contr_loss=infonce",
                "--logsumexp_penalty_coeff=0.1",
                "--normalize_repr",
                "--discounting_cl=0.99",
                "--future_state_rwd_sampling=geometric",
                "--no-layer_norm_crl",
                "--no-use_residual_blocks",
                "--no-visualize_reward",
            ],
            "rnd": ["--rnd_lr=0.0003", "--rnd_number_hiddens=2", "--rnd_hidden_dim=256", "--rnd_embed_dim=512"],
            "icm": [
                "--icm_lr=0.0003",
                "--icm_number_hiddens=2",
                "--icm_hidden_dim=1024",
                "--icm_embed_dim=512",
                "--icm_forward_loss_weight=0.2",
            ],
            "apt": [
                "--contrastive_hidden_dim=1024",
                "--contrastive_number_hiddens=2",
                "--repr_dim=64",
                "--energy_fn=l1",
                "--contr_loss=infonce",
                "--normalize_repr",
                "--noise_std=0.5",
                "--no-layer_norm_crl",
            ],
        }
        command.extend(method_flags[args.robotics_method])

    manifest = {
        "method": args.robotics_method,
        "run_name": args.method,
        "environment": args.robotics_env,
        "seed": args.seed,
        "total_timesteps": args.total_timesteps,
        "upstream_commit": UPSTREAM_COMMIT,
        "command": command,
    }
    (results_dir / "launch_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("Launching:", " ".join(command), flush=True)
    if args.dry_run:
        return
    # Upstream creates a relative runs/ directory even when W&B tracking and
    # checkpoints are disabled. The SIF source tree is read-only, so give all
    # incidental relative output a writable home inside this run's results.
    completed = subprocess.run(command, cwd=results_dir, env=env)
    if args.robotics_method != "random" and completed.returncode == 0:
        convert_csv(results_dir, manifest)
    if completed.returncode:
        raise SystemExit(completed.returncode)


if __name__ == "__main__":
    main()
