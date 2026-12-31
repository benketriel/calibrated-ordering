#!/usr/bin/env python3
"""Experiment runner for the Craftax or robotics stack.

Spawns each experiment in its own subprocess (one process per run) so the GPU
is fully released between runs -- this avoids the JAX/XLA GPU-memory leakage
seen when running many configs back-to-back inside a single process.

Run configuration syntax
-------------------------
Each run is a ``(method, seed)`` pair. Methods are defined once in ``RUN_SPECS``
below and partitioned into dependency suites. The user must select exactly one
suite so every child process inherits the interpreter that launched this file.

Folder / claim protocol
------------------------
Every run owns ``<results-root>/<method>_<seed>/``. Before launching, the runner
atomically claims the run by creating that directory with ``os.makedirs`` (no
``exist_ok``): if it already exists the run is considered finished or claimed by
another runner instance, and is skipped. This makes it safe to launch several
runners in parallel over the same list.

After a subprocess exits, the run's ``metrics.jsonl`` / ``run_summary.json`` are
checked for completeness (expected number of PPO updates). If complete, the run
is kept regardless of the process exit code (a non-zero code is treated as a
false alarm). If incomplete, the folder is removed so the run can be retried on
a later pass.

Usage
-----
    .venv/bin/python run_experiment.py --suite craftax
    .venv-robotics/bin/python run_experiment.py --suite robotics
    .venv/bin/python run_experiment.py --suite craftax --only calor ctec
    .venv-robotics/bin/python run_experiment.py --suite robotics --seeds 0,1,2
    .venv/bin/python run_experiment.py --suite craftax --list
    .venv-robotics/bin/python run_experiment.py --suite robotics --dry-run
"""

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys

# Batch geometry shared by all scripts. Passed explicitly so the completion
# check can compute the expected number of PPO updates deterministically.
NUM_ENVS = 1024
NUM_STEPS = 64
NUM_REPEATS = 1

SUPERVISED = int(250e6)
FULL_EXPERIMENT = int(1e9)
# Use 500M interactions for all robotics environments, extending Arm Binpick
# Hard beyond the published C-TeC budget of 250M.
ROBOTICS_FINAL_STEPS = int(500e6)

SEEDS = list(range(5))

# Overridable at runtime via CLI (see main()).
_TIMESTEPS_OVERRIDE = None
_NUM_ENVS_OVERRIDE = None
_NUM_STEPS_OVERRIDE = None


# Method registry: name -> spec.
#   script    : training entry point to launch.
#   flags     : extra CLI flags appended to the base command.
#   timesteps : total env steps for the run (defaults to FULL_EXPERIMENT).
#   num_envs / num_steps: optional method-specific rollout geometry.
RUN_SPECS = {
    # --- Core -------------------------------------------------------------
    "calor":              {"script": "ppo_calor.py", "flags": []},

    # --- CALOR mechanism ablations ---------------------------------------
    # Reward ablations leave both learning objectives active and only remove
    # the corresponding signal supplied to PPO.
    "calor_reconstruction_only": { "script": "ppo_calor.py", "flags": ["--calor_density_reward_coeff", "0"] },
    "calor_density_only": { "script": "ppo_calor.py", "flags": ["--calor_reconstruction_reward_coeff", "0"] },
    "calor_density_only_no_ep_len_loss": { "script": "ppo_calor.py", "flags": ["--calor_reconstruction_reward_coeff", "0", "--calor_episode_length_ordering_loss_weight", "0.0"] },
    # Loss ablations change the learned rarity predictor itself.
    "calor_no_ordering_loss": { "script": "ppo_calor.py", "flags": ["--calor_ordering_loss_weight", "0", "--calor_episode_length_ordering_loss_weight", "0.0"] },
    "calor_no_ep_len_loss": { "script": "ppo_calor.py", "flags": ["--calor_episode_length_ordering_loss_weight", "0.0"] },
    "calor_no_neighbors_ordering_loss": { "script": "ppo_calor.py", "flags": ["--calor_ordering_loss_weight", "0"] },
    "calor_no_calibration_loss": { "script": "ppo_calor.py", "flags": ["--calor_calibration_loss_weight", "0"] },
    # Survival control: PPO sees only a constant per-step bonus equal to CALOR's
    # measured mean intrinsic reward (1.4667 over the full 1B run, rounded).
    # Isolates how much of CALOR's result is explained by a positive reward mean
    # rather than by which states that reward prefers.
    "calor_alive_only": { "script": "ppo_calor.py", "flags": ["--calor_density_reward_coeff", "0", "--calor_reconstruction_reward_coeff", "0", "--calor_alive_reward_coeff", "1.5"] },
    # Fairness control for the nearest-neighbor rarity ordering: draw each
    # ranking minibatch from a contiguous rollout slice, as a method that does
    # not decorrelate its batch would, keeping everything else identical.
    "calor_correlated_batch": { "script": "ppo_calor.py", "flags": ["--no-calor_decorrelate_minibatches"] },

    # --- CALOR sensitivity / appendix ------------------------------------
    # Pareto shape parameter other than alpha = 2
    "calor_shape_1": { "script": "ppo_calor.py", "flags": ["--calor_pareto_shape", "1"] },
    "calor_shape_3": { "script": "ppo_calor.py", "flags": ["--calor_pareto_shape", "3"] },
    # Misc
    "calor_standard_mse": { "script": "ppo_calor.py", "flags": ["--no-calor_error_weighted_reconstruction"] },
    # PPO discount ablations. Match the comparison methods' discount in CALOR
    # without introducing their recurrent policy or learning-rate schedule.
    "calor_benchmark_gamma": { "script": "ppo_calor.py", "flags": ["--gamma", "0.99"] },
    # Simplest CALOR variant on the shared benchmark PPO settings: retain the
    # core calibration and nearest-neighbor ordering objectives, but omit the
    # episode-length ordering, error-weighted MSE, and batch decorrelation.
    "calor_core_benchmark": { "script": "ppo_calor.py", "flags": [
        "--gamma", "0.99",
        "--calor_episode_length_ordering_loss_weight", "0.0",
        "--no-calor_error_weighted_reconstruction",
        "--no-calor_decorrelate_minibatches",
    ] },
    # Conversely, retain each baseline's published configuration while using
    # CALOR's longer-horizon discount.
    "icm_gamma_0999": { "script": "ppo.py", "flags": ["--train_icm", "--recurrent_policy", "--exploration_update_epochs", "1", "--icm_latent_size", "512", "--icm_layer_size", "256", "--icm_num_layers", "2", "--gamma", "0.999"] },
    "rnd_gamma_0999": { "script": "ppo.py", "flags": ["--use_rnd", "--recurrent_policy", "--exploration_update_epochs", "1", "--rnd_output_size", "512", "--rnd_layer_size", "256", "--rnd_num_layers", "2", "--gamma", "0.999"] },
    # --- Paper comparison set --------------------------------------------
    # Deliberately narrow: these are the methods used by the C-TeC Craftax
    # comparison and for which a public reference implementation is available.
    # These are the only retained intrinsic-comparison implementations.
    # Table 7 and the released E3B launcher disagree about the ICM architecture.
    # Reproduce the executable E3B artifact: its 32-D embedding keeps the raw
    # elliptical bonus on the scale used by the released comparison. ICM and
    # RND remain on the paper-table settings because they do not use E3B's
    # dimension-sensitive inverse-covariance bonus.
    "rnd":                {"script": "ppo.py",       "flags": ["--use_rnd", "--recurrent_policy", "--exploration_update_epochs", "1", "--rnd_output_size", "512", "--rnd_layer_size", "256", "--rnd_num_layers", "2"]},
    "icm":                {"script": "ppo.py",       "flags": ["--train_icm", "--recurrent_policy", "--exploration_update_epochs", "1", "--icm_latent_size", "512", "--icm_layer_size", "256", "--icm_num_layers", "2"]},
    "e3b":                {"script": "ppo.py",       "flags": ["--train_icm", "--use_e3b", "--icm_reward_coeff", "0", "--recurrent_policy", "--exploration_update_epochs", "1", "--icm_latent_size", "32", "--icm_layer_size", "256", "--icm_num_layers", "3"]},
    "ctec":               {"script": "ppo_ctec.py",   "flags": []},
    # ETD (Jiang et al., ICLR 2025), ported from the authors' release onto the
    # C-TeC PPO protocol. Not part of the original C-TeC comparison set.
    "etd":                {"script": "ppo_etd.py",    "flags": []},

    # Sparse-reward PPO is the supervised control rather than an intrinsic
    # exploration method, so there is intentionally no unsupervised "ppo" run.
    "ppo_supervised":     {"script": "ppo.py",       "flags": ["--supervised"], "timesteps": SUPERVISED},
}

# Supervised variants differ from their unsupervised definitions only by making
# task reward visible, using a shorter budget, and receiving a distinct name.
COMPARISON_METHODS = ("calor", "ctec", "e3b", "rnd", "icm")
SUPERVISED_METHODS = (
    *COMPARISON_METHODS,
)
for _method in SUPERVISED_METHODS:
    _base = RUN_SPECS[_method]
    RUN_SPECS[f"{_method}_supervised"] = {"script": _base["script"], "flags": [*_base["flags"], "--supervised"], "timesteps": SUPERVISED, }

# C-TeC robotics suite.  These are final paper runs only: smoke and pilot runs
# should be launched with explicit overrides, not added to the paper registry.
# All learned methods share the authors' pinned SAC scaffold and published
# Tables 2--4 configuration.  The custom random control is deliberately not
# registered because its coverage estimator differs from the released methods.
ROBOTICS_METHODS = ("calor", "ctec", "rnd", "icm", "apt")
ROBOTICS_ENVS = {
    "ant_hardest": {"name": "ant_hardest_maze", "num_envs": 1024, "batch_size": 1024},
    "humanoid_u_maze": {"name": "humanoid_u_maze", "num_envs": 256, "batch_size": 256},
    "arm_binpick_hard": {
        "name": "arm_binpick_hard",
        "num_envs": 1024,
        "batch_size": 1024,
    },
}
for _env_label, _env in ROBOTICS_ENVS.items():
    for _method in ROBOTICS_METHODS:
        RUN_SPECS[f"{_method}_{_env_label}"] = {
            "script": "robotics/run_robotics.py",
            "flags": [
                "--robotics_method", _method,
                "--robotics_env", _env["name"],
                "--batch_size", str(_env["batch_size"]),
            ],
            "timesteps": _env.get("timesteps", ROBOTICS_FINAL_STEPS),
            "num_envs": _env["num_envs"],
            "num_steps": 62,
        }


def method_timesteps(name):
    if _TIMESTEPS_OVERRIDE is not None:
        return _TIMESTEPS_OVERRIDE
    return RUN_SPECS[name].get("timesteps", FULL_EXPERIMENT)


def method_geometry(name):
    """Return rollout geometry, honoring explicit launcher-wide overrides."""
    spec = RUN_SPECS[name]
    num_envs = _NUM_ENVS_OVERRIDE if _NUM_ENVS_OVERRIDE is not None else spec.get("num_envs", NUM_ENVS)
    num_steps = _NUM_STEPS_OVERRIDE if _NUM_STEPS_OVERRIDE is not None else spec.get("num_steps", NUM_STEPS)
    return num_envs, num_steps


def expected_updates(name, timesteps):
    """Number of PPO updates (= metric rows) a complete run should produce."""
    num_envs, num_steps = method_geometry(name)
    return timesteps // num_steps // num_envs


def build_runs(methods, seeds):
    """Expand the (method x seed) grid into an ordered list of (method, seed)."""
    runs = []
    for seed in seeds:
        for name in methods:
            runs.append((name, seed))
    return runs


def build_robotics_runs(methods, seeds):
    """Group robotics runs by environment, then seed, then method."""
    methods_by_env = {}
    for name in methods:
        flags = RUN_SPECS[name]["flags"]
        env_name = flags[flags.index("--robotics_env") + 1]
        methods_by_env.setdefault(env_name, []).append(name)

    runs = []
    for env in ROBOTICS_ENVS.values():
        for seed in seeds:
            for name in methods_by_env.get(env["name"], []):
                runs.append((name, seed))
    return runs


def run_dir_for(results_root, name, seed):
    return os.path.join(results_root, f"{name}_{seed}")


def count_metric_rows(metrics_path):
    if not os.path.isfile(metrics_path):
        return 0
    n = 0
    with open(metrics_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                n += 1
    return n


def is_complete(run_dir, name, timesteps):
    """A run is complete if it wrote its summary or a full metrics.jsonl."""
    if os.path.isfile(os.path.join(run_dir, "run_summary.json")):
        return True
    rows = count_metric_rows(os.path.join(run_dir, "metrics.jsonl"))
    return rows >= expected_updates(name, timesteps)


def build_command(name, seed, run_dir, use_wandb):
    spec = RUN_SPECS[name]
    num_envs, num_steps = method_geometry(name)
    cmd = [
        sys.executable, spec["script"],
        "--seed", str(seed),
        "--method", name,
        "--wandb_name", f"{name}_{seed}",
        "--results_dir", run_dir,
        "--total_timesteps", str(method_timesteps(name)),
        "--num_envs", str(num_envs),
        "--num_steps", str(num_steps),
        "--num_repeats", str(NUM_REPEATS),
    ]
    cmd += ["--use_wandb"] if use_wandb else ["--no-use_wandb"]
    cmd += spec["flags"]
    return cmd


def format_command(cmd, env):
    """Format a subprocess command with the relevant per-run environment."""
    env_prefix = []
    for key in (
        "CUDA_VISIBLE_DEVICES",
        "XLA_PYTHON_CLIENT_PREALLOCATE",
        "XLA_PYTHON_CLIENT_MEM_FRACTION",
    ):
        if key in env:
            env_prefix.append(f"{key}={shlex.quote(env[key])}")
    return " ".join(env_prefix + [shlex.quote(part) for part in cmd])


def claim(run_dir):
    """Atomically claim a run by creating its directory. False if already taken."""
    try:
        os.makedirs(run_dir)
        return True
    except FileExistsError:
        return False


def main():
    global _NUM_ENVS_OVERRIDE, _NUM_STEPS_OVERRIDE, _TIMESTEPS_OVERRIDE
    parser = argparse.ArgumentParser(description="Exploration experiment runner")
    parser.add_argument(
        "--suite",
        choices=("craftax", "robotics"),
        required=True,
        help="Dependency stack to run",
    )
    parser.add_argument("--only", nargs="+", metavar="METHOD",
                        help="Restrict to method names in the selected suite (default: the whole suite)")
    parser.add_argument("--seeds", type=str, default=None,
                        help="Comma-separated seeds to run (default: %s)" % ",".join(map(str, SEEDS)))
    parser.add_argument("--results-root", type=str, default="results",
                        help="Root directory for run folders")
    parser.add_argument("--no-wandb", action="store_true",
                        help="Disable Weights & Biases logging for all runs")
    parser.add_argument("--preallocate", action="store_true",
                        help="Preallocate GPU memory instead of growing the JAX pool on demand")
    parser.add_argument("--mem-fraction", type=float, default=0.9,
                        help="GPU fraction reserved per subprocess when --preallocate is enabled")
    parser.add_argument("--gpu", type=str, default=None,
                        help="CUDA GPU id(s) to expose to each subprocess via CUDA_VISIBLE_DEVICES "
                             "(e.g. '1' for the second physical GPU, or '0,1' for both). "
                             "If unset, inherit the current environment.")
    parser.add_argument("--timesteps", type=lambda x: int(float(x)), default=None,
                        help="Override total_timesteps for every run")
    parser.add_argument("--num-envs", type=int, default=None,
                        help="Override parallel envs for every run (otherwise use method/default geometry)")
    parser.add_argument("--num-steps", type=int, default=None,
                        help="Override rollout length for every run (otherwise use method/default geometry)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the planned command for each pending run, launch nothing")
    parser.add_argument("--list", action="store_true", dest="list_status",
                        help="Print each run's status (done/claimed/pending/missing) and exit")
    args = parser.parse_args()

    # The Arrhenius launcher sets this so each independently cancellable Slurm
    # job atomically claims one pending run and then exits. It is intentionally
    # not a user-facing command-line option.
    claim_one = os.environ.get("CRAFTAX_CLAIM_ONE_RUN") == "1"

    _NUM_ENVS_OVERRIDE = args.num_envs
    _NUM_STEPS_OVERRIDE = args.num_steps
    _TIMESTEPS_OVERRIDE = args.timesteps

    def belongs_to_selected_suite(name):
        is_robotics = RUN_SPECS[name]["script"] == "robotics/run_robotics.py"
        return is_robotics == (args.suite == "robotics")

    suite_methods = [name for name in RUN_SPECS if belongs_to_selected_suite(name)]
    methods = args.only if args.only else suite_methods
    for m in methods:
        if m not in RUN_SPECS:
            parser.error(f"Unknown method '{m}'. Known: {', '.join(RUN_SPECS)}")
        if not belongs_to_selected_suite(m):
            parser.error(f"Method '{m}' does not belong to the {args.suite} suite")

    seeds = SEEDS if args.seeds is None else [int(s) for s in args.seeds.split(",") if s.strip() != ""]

    runs = build_robotics_runs(methods, seeds) if args.suite == "robotics" else build_runs(methods, seeds)

    # Status listing mode: report and exit without touching anything.
    if args.list_status:
        for name, seed in runs:
            run_dir = run_dir_for(args.results_root, name, seed)
            spec = RUN_SPECS[name]
            if not os.path.isdir(run_dir):
                status = "pending"
            elif is_complete(run_dir, name, method_timesteps(name)):
                status = "done"
            else:
                status = "claimed/incomplete"
            print(f"{name}_{seed:<3} {status:>18}  {run_dir}")
        return

    env = os.environ.copy()
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "true" if args.preallocate else "false"
    if args.preallocate:
        env["XLA_PYTHON_CLIENT_MEM_FRACTION"] = str(args.mem_fraction)
    else:
        env.pop("XLA_PYTHON_CLIENT_MEM_FRACTION", None)
    if args.gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = args.gpu

    total = len(runs)
    launched = skipped = completed = failed = selected = 0

    for idx, (name, seed) in enumerate(runs, start=1):
        if claim_one and selected >= 1:
            break

        spec = RUN_SPECS[name]
        run_dir = run_dir_for(args.results_root, name, seed)
        tag = f"[{idx}/{total}] {name}_{seed}"

        if not os.path.isfile(spec["script"]):
            print(f"{tag}: SKIP (missing script {spec['script']})")
            skipped += 1
            continue

        cmd = build_command(name, seed, run_dir, use_wandb=not args.no_wandb)

        if args.dry_run:
            # Show what would run only for not-yet-claimed runs.
            if os.path.isdir(run_dir):
                print(f"{tag}: exists -> would skip ({run_dir})")
            else:
                print(f"{tag}: {format_command(cmd, env)}")
                selected += 1
            continue

        if not claim(run_dir):
            print(f"{tag}: SKIP (folder exists -> finished or claimed) {run_dir}")
            skipped += 1
            continue

        selected += 1
        print(f"{tag}: launching -> {format_command(cmd, env)}")
        result = subprocess.run(cmd, env=env)

        if is_complete(run_dir, name, method_timesteps(name)):
            if result.returncode != 0:
                print(f"{tag}: exit code {result.returncode} but metrics complete -> treating as done")
            else:
                print(f"{tag}: done")
            completed += 1
            launched += 1
        else:
            print(f"{tag}: FAILED (exit {result.returncode}, metrics incomplete) -> removing {run_dir}")
            shutil.rmtree(run_dir, ignore_errors=True)
            failed += 1
            launched += 1

    if not args.dry_run:
        print(f"\nSummary: {total} runs | launched {launched} | "
              f"completed {completed} | failed {failed} | skipped {skipped}")


if __name__ == "__main__":
    main()
