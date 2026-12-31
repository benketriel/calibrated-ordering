#!/usr/bin/env python3
"""Uniform-random policy control for the released C-TeC robotics tasks."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import time

import jax
import jax.numpy as jnp
from brax import envs
from brax.v1 import envs as envs_v1

from utils import DiscretizedDensity, create_env


def scalar(value):
    return float(jax.device_get(value))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env_name", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--num_timesteps", type=int, required=True)
    parser.add_argument("--num_envs", type=int, default=1024)
    parser.add_argument("--unroll_length", type=int, default=62)
    parser.add_argument("--num_evals", type=int, default=2000)
    parser.add_argument("--episode_length", type=int, default=1000)
    parser.add_argument("--results_dir", required=True)
    parser.add_argument("--track", action="store_true")
    parser.add_argument("--wandb_project_name", default="calor-robotics")
    parser.add_argument("--run_name", default="random")
    args = parser.parse_args()

    env_args = argparse.Namespace(
        env_name=args.env_name, backend=None, include_goal_in_obs=False, use_dense_reward=False, eval_env=None
    )
    env = create_env(env_args)
    goal_indices = env.goal_indices
    goal_dim = int(goal_indices.shape[-1])
    if isinstance(env, envs.Env):
        env = envs.training.wrap(env, episode_length=args.episode_length, action_repeat=1)
    else:
        env = envs_v1.wrappers.wrap_for_training(env, episode_length=args.episode_length, action_repeat=1)

    reset_key, loop_key = jax.random.split(jax.random.PRNGKey(args.seed))
    # Brax's training wrapper already vectorizes reset/step over the leading
    # key/state dimension (the reference trainers pmap this same call).
    state = jax.jit(env.reset)(jax.random.split(reset_key, args.num_envs))
    action_size = env.action_size

    @jax.jit
    def rollout(state, key):
        def step(carry, _):
            state, key = carry
            key, action_key = jax.random.split(key)
            actions = jax.random.uniform(action_key, (args.num_envs, action_size), minval=-1.0, maxval=1.0)
            state = env.step(state, actions)
            return (state, key), state.obs[:, goal_indices]

        return jax.lax.scan(step, (state, key), None, length=args.unroll_length)

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    density = DiscretizedDensity(goal_dim=goal_dim, bin_width=0.5)
    metrics_path = results_dir / "metrics.jsonl"
    csv_path = results_dir / "logs.csv"
    csv_file = csv_path.open("w", newline="", encoding="utf-8")
    writer = csv.DictWriter(csv_file, fieldnames=["training_steps", "training/num_visited_unique_state"])
    writer.writeheader()

    wandb = None
    if args.track:
        import wandb as wandb_module

        wandb = wandb_module
        wandb.init(project=args.wandb_project_name, name=args.run_name, config=vars(args))

    chunks = math.ceil(args.num_timesteps / (args.num_envs * args.unroll_length))
    eval_every = max(1, chunks // max(1, args.num_evals - 1))
    started = time.time()
    with metrics_path.open("w", encoding="utf-8") as metrics_file:
        for chunk in range(chunks):
            (state, loop_key), positions = rollout(state, loop_key)
            density.update_count(jax.device_get(positions))
            steps = min((chunk + 1) * args.num_envs * args.unroll_length, args.num_timesteps)
            if chunk % eval_every == 0 or chunk + 1 == chunks:
                row = {
                    "training_steps": steps,
                    "training/num_visited_unique_state": density.num_states(),
                    "training/walltime": time.time() - started,
                }
                writer.writerow({key: row[key] for key in writer.fieldnames})
                csv_file.flush()
                metrics_file.write(json.dumps(row) + "\n")
                metrics_file.flush()
                if wandb is not None:
                    wandb.log(row, step=steps)
    csv_file.close()
    summary = {
        "method": "random",
        "environment": args.env_name,
        "seed": args.seed,
        "total_timesteps": args.num_timesteps,
        "num_visited_unique_state": density.num_states(),
    }
    (results_dir / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if wandb is not None:
        wandb.finish()


if __name__ == "__main__":
    main()
