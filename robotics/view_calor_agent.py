#!/usr/bin/env python3
"""Load a final robotics CALOR checkpoint and render a policy rollout.

The result is a self-contained Brax HTML viewer.  It can be opened locally in
any modern browser and includes play/pause, camera, and playback controls.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import webbrowser


ROOT = Path(__file__).resolve().parents[1]
CTEC_SOURCE = ROOT / ".robotics" / "c-tec" / "ctec_robotics"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "checkpoint",
        type=Path,
        help="CALOR run directory or its ckpt/sac_final.pkl file",
    )
    parser.add_argument(
        "--args",
        dest="args_path",
        type=Path,
        help="args.json path (normally discovered beside the checkpoint)",
    )
    parser.add_argument("--output", type=Path, help="output HTML path")
    parser.add_argument("--steps", type=int, default=300, help="rollout length (default: 300)")
    parser.add_argument("--seed", type=int, help="rollout seed (default: training seed)")
    parser.add_argument(
        "--deterministic",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="use the mean action instead of sampling (default: true)",
    )
    parser.add_argument("--open", action="store_true", help="open the resulting viewer in a browser")
    parser.add_argument("--height", type=int, default=720, help="viewer height in pixels")
    parser.add_argument(
        "--platform",
        choices=("cpu", "gpu", "auto"),
        default="cpu",
        help="JAX backend; CPU is sufficient for playback (default: cpu)",
    )
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if args.height < 1:
        parser.error("--height must be positive")
    return args


def resolve_files(checkpoint_arg: Path, args_arg: Path | None) -> tuple[Path, Path, Path]:
    supplied = checkpoint_arg.expanduser().resolve()
    if supplied.is_dir():
        run_dir = supplied
        checkpoint = run_dir / "ckpt" / "sac_final.pkl"
    else:
        checkpoint = supplied
        run_dir = checkpoint.parent.parent if checkpoint.parent.name == "ckpt" else checkpoint.parent

    args_path = args_arg.expanduser().resolve() if args_arg else run_dir / "args.json"
    if not checkpoint.is_file():
        raise SystemExit(f"Checkpoint not found: {checkpoint}")
    if not args_path.is_file():
        raise SystemExit(f"Run configuration not found: {args_path} (or pass --args)")
    return checkpoint, args_path, run_dir


def main() -> None:
    cli = parse_args()
    checkpoint, args_path, run_dir = resolve_files(cli.checkpoint, cli.args_path)

    # JAX must see this before it is imported.  The isolated robotics venv can
    # contain a CUDA plugin even on a machine without a visible CUDA device.
    if cli.platform != "auto":
        os.environ["JAX_PLATFORMS"] = cli.platform
    if not CTEC_SOURCE.is_dir():
        raise SystemExit("C-TeC source is missing; run `python3.10 robotics/setup_robotics.py` first")
    sys.path.insert(0, str(CTEC_SOURCE))
    sys.path.insert(0, str(ROOT / "robotics"))

    import flax.linen as nn
    import jax
    from brax.io import html
    from brax.io import model
    import model_utils as sac_networks
    from utils import create_env

    config = json.loads(args_path.read_text(encoding="utf-8"))
    env_name = config.get("env_name")
    if not env_name:
        raise SystemExit(f"Missing env_name in {args_path}")

    env_args = argparse.Namespace(**config)
    env_args.backend = config.get("backend")
    env_args.include_goal_in_obs = config.get("include_goal_in_obs", False)
    env_args.use_dense_reward = config.get("use_dense_reward", False)
    env = create_env(env_args)

    activation_name = str(config.get("activation", "nn.relu")).removeprefix("nn.")
    activations = {
        "relu": nn.relu,
        "tanh": nn.tanh,
        "elu": nn.elu,
        "gelu": nn.gelu,
        "silu": nn.silu,
        "swish": nn.swish,
        "leaky_relu": nn.leaky_relu,
    }
    if activation_name not in activations:
        raise SystemExit(f"Unsupported saved activation: {config.get('activation')!r}")

    hidden_dims = [int(config["agent_hidden_dim"])] * int(config["agent_number_hiddens"])
    networks = sac_networks.make_sac_networks(
        observation_size=env.observation_size,
        action_size=env.action_size,
        preprocess_observations_fn=lambda observation, _params: observation,
        hidden_layer_sizes=hidden_dims,
        activation=activations[activation_name],
        layer_norm=bool(config.get("layer_norm", False)),
    )
    params = model.load_params(checkpoint)
    if not isinstance(params, tuple) or len(params) != 2:
        raise SystemExit("Checkpoint is not a CALOR playback checkpoint (expected normalizer and policy params)")
    policy = sac_networks.make_inference_fn(networks)(params, deterministic=cli.deterministic)

    reset = jax.jit(env.reset)
    step = jax.jit(env.step)
    act = jax.jit(policy)
    key = jax.random.PRNGKey(config.get("seed", 0) if cli.seed is None else cli.seed)
    key, reset_key = jax.random.split(key)
    state = reset(reset_key)
    trajectory = []
    rewards = []
    successes = []
    print(f"Rolling out {env_name} for {cli.steps} steps (first step compiles JAX)...", flush=True)
    for _ in range(cli.steps):
        trajectory.append(state.pipeline_state)
        key, action_key = jax.random.split(key)
        action, _ = act(state.obs, action_key)
        state = step(state, action)
        rewards.append(float(state.reward))
        if "success" in state.metrics:
            successes.append(float(state.metrics["success"]))
    trajectory.append(state.pipeline_state)

    output = cli.output.expanduser().resolve() if cli.output else run_dir / "calor_rollout.html"
    output.parent.mkdir(parents=True, exist_ok=True)
    system = env.sys.tree_replace({"opt.timestep": env.dt})
    output.write_text(html.render(system, trajectory, height=cli.height), encoding="utf-8")
    print(f"Viewer written to {output}")
    print(f"Return: {sum(rewards):.3f}; success frames: {sum(successes):.0f}/{len(successes)}")
    if cli.open:
        if not webbrowser.open(output.as_uri()):
            print("Could not launch a browser automatically; open the HTML file manually.", file=sys.stderr)


if __name__ == "__main__":
    main()
