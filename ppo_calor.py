"""PPO with CALibrated ORdinal (CALOR) exploration.

The encoder/decoder is optimized only for observation reconstruction. A
separate predictor learns a rarity ordering supplied by within-minibatch
nearest-neighbor distances. Its positive outputs are quantile-matched to a
Pareto law, making alpha times their logarithm a calibrated negative-log tail
mass (not a pointwise visitation-density estimate). An optional second
ordering objective ranks the same predictions by episode age. The policy
receives a fixed-weighted sum of this rank-tail reward and
observation-reconstruction MSE.

The PPO learner is adapted from Craftax Baselines
(github.com/MichaelTMatthews/Craftax_Baselines), which in turn adapts PureJaxRL
by Chris Lu (github.com/luchris429/purejaxrl).
"""

import argparse
import json
import os
import sys
import time
import pickle

# Grow the JAX device-memory pool on demand. Launchers can explicitly opt back
# into preallocation by setting this before starting the process.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import numpy as np
import optax
import matplotlib.pyplot as plt

from craftax.craftax.constants import Action as CraftaxAction, Achievement as CraftaxAchievement
from craftax.craftax.envs.craftax_pixels_env import CraftaxPixelsEnv
from craftax.craftax.envs.craftax_symbolic_env import CraftaxSymbolicEnv
from craftax.craftax.play_craftax import CraftaxRenderer as CraftaxModernRenderer
from craftax.craftax.constants import BLOCK_PIXEL_SIZE_HUMAN as BLOCK_PIXEL_SIZE_HUMAN_MODERN
from craftax.craftax_classic.constants import (
    Action as CraftaxClassicAction,
    Achievement as CraftaxClassicAchievement,
    BLOCK_PIXEL_SIZE_HUMAN as BLOCK_PIXEL_SIZE_HUMAN_CLASSIC,
)
from craftax.craftax_classic.envs.craftax_pixels_env import CraftaxClassicPixelsEnv
from craftax.craftax_classic.envs.craftax_symbolic_env import CraftaxClassicSymbolicEnv
from craftax.craftax_classic.play_craftax_classic import CraftaxRenderer as CraftaxClassicRenderer
from craftax.craftax_env import make_craftax_env_from_name
from craftax.craftax.renderer import make_craftax_pixel_renderer as make_craftax_modern_pixel_renderer
from craftax.craftax_classic.renderer import make_craftax_pixel_renderer as make_craftax_classic_pixel_renderer

import wandb
from typing import NamedTuple

from flax.training import orbax_utils
from flax.training.train_state import TrainState
import flax.serialization
from orbax.checkpoint import PyTreeCheckpointer, CheckpointManagerOptions, CheckpointManager

import logz.batch_logging as batch_logging
from logz.batch_logging import create_log_dict
from models.actor_critic import ActorCritic, ActorCriticConv
from models.calor import (
    CALORDecoder,
    CALOREncoder,
    CALORConvDecoder,
    CALORConvEncoder,
    CALORPredictor,
)
from models.ewma import ewma_denormalize, ewma_init, ewma_normalize, ewma_update, EwmaState
from wrappers import LogWrapper, OptimisticResetVecEnvWrapper, BatchEnvWrapper, AutoResetEnvWrapper

EPSILON = 1e-8
PAIRWISE_CHUNK_SIZE = 128

action_labels = {
    0: ("NOOP", ""),
    1: ("left", ""),
    2: ("right", ""),
    3: ("up", ""),
    4: ("down", ""),
    5: ("interact", ""),
    6: ("sleep", "locks all inputs until woken by full energy or damage"),
    7: ("wall", "requires: 1 stone"),
    8: ("crafting bench", "requires: 2 wood"),
    9: ("furnace", "requires: 4 stone"),
    10: ("plant tree", "requires: 1 sapling"),
    11: ("wooden pick", "requires: 1 wood 1 crafting"),
    12: ("stone pick", "requires: 1 wood 1 stone 1 crafting"),
    13: ("iron pick", "requires: 1 wood 1 coal 1 iron 1 crafting 1 furnace"),
    14: ("wooden sword", "requires: 1 wood 1 crafting"),
    15: ("stone sword", "requires: 1 wood 1 stone 1 crafting"),
    16: ("iron sword", "requires: 1 wood 1 coal 1 iron 1 crafting 1 furnace"),
}


def _print_visualize_controls():
    action_help = "\n".join(
        f"  {action_id}: {label}" + (f" ({note})" if note else "") for action_id, (label, note) in action_labels.items()
    )
    print(
        "Visualize controls: <nothing>=agent step, <n>=force action n, "
        "a=run to next achievement, i=run to iron, d=run to diamond, "
        "rN=run to intrinsic reward >= N, "
        "rrN=run to reconstruction reward >= N, "
        "rxN=run to Pareto x >= N, q=quit.\n"
        f"Action labels:\n{action_help}"
    )


_REWARD_SKIP_COMMANDS = (
    ("rr", "reconstruction_reward", "reconstruction"),
    ("rx", "x", "Pareto x"),
    ("r", "total_reward", "intrinsic"),
)


def _parse_reward_skip_command(command):
    """Return (output key, label, threshold) for an r-prefixed command."""
    for prefix, output_key, label in _REWARD_SKIP_COMMANDS:
        if command.startswith(prefix):
            threshold_text = command[len(prefix) :]
            try:
                threshold = float(threshold_text)
            except ValueError as error:
                raise ValueError(
                    f"Invalid {label} reward threshold {command!r}; " f"use {prefix}N, for example {prefix}2."
                ) from error
            if not np.isfinite(threshold):
                raise ValueError(f"Invalid {label} reward threshold {command!r}; " "the threshold must be finite.")
            return output_key, label, threshold
    return None


_local_log_file = None

ACHIEVEMENT_NAMES = tuple(a.name.lower() for a in CraftaxClassicAchievement)

_EXTRA_SCALAR_METRIC_KEYS = (
    "calor_total_loss",
    "calor_reconstruction_loss",
    "calor_reconstruction_objective",
    "calor_map_reconstruction_loss",
    "calor_inventory_reconstruction_loss",
    "calor_rest_reconstruction_loss",
    "calor_image_reconstruction_loss",
    "calor_latent_mean",
    "calor_latent_std",
    "calor_calibration_loss",
    "calor_ordering_loss",
    "calor_episode_length_ordering_loss",
    "calor_nearest_distance_mean",
    "calor_nearest_distance_std",
    "calor_episode_length_mean",
    "calor_episode_length_std",
    "calor_episode_length_min",
    "calor_episode_length_max",
    "calor_x_mean",
    "calor_x_max",
    "reward_i",
    "reward_i_std",
    "reward_i_max",
    "reward_i_calor",
    "reward_i_calor_std",
    "reward_i_reconstruction",
    "reward_i_reconstruction_std",
    "reward_i_reconstruction_max",
    "reconstruction_reward_ewma_rms",
    "reward_e",
    "return_ewma_mean",
    "return_ewma_std",
    "targets_env_mean",
    "targets_env_std",
    "returned_raw_episode_returns",
)


def _add_extra_scalar_metrics(to_log, metric):
    for key, value in metric.items():
        if key in _EXTRA_SCALAR_METRIC_KEYS:
            to_log[key] = value


def _batch_log_and_release(update_step, to_log, config):
    """Log to W&B, then drop logz's completed per-update cache."""
    step = int(update_step)
    batch_logging.batch_log(update_step, to_log, config)
    if len(batch_logging.batch_logs.get(step, ())) >= config["NUM_REPEATS"]:
        del batch_logging.batch_logs[step]
    if len(batch_logging.log_times) > 2:
        batch_logging.log_times[:] = batch_logging.log_times[-2:]


def _init_local_log(path):
    global _local_log_file
    os.makedirs(os.path.dirname(path), exist_ok=True)
    _local_log_file = open(path, "a", encoding="utf-8")


def _local_log_callback(metric, update_step, config):
    """Host-side callback: append one JSON line per update step."""
    global _local_log_file
    if _local_log_file is None:
        return
    step = int(update_step)
    to_log = create_log_dict(metric, config)
    _add_extra_scalar_metrics(to_log, metric)
    row = {"update_step": step}
    for key, value in to_log.items():
        if hasattr(value, "item"):
            value = value.item()
        elif hasattr(value, "tolist"):
            value = value.tolist()
        row[key] = value
    _local_log_file.write(json.dumps(row) + "\n")
    _local_log_file.flush()


def _close_local_log():
    global _local_log_file
    if _local_log_file is not None:
        _local_log_file.close()
        _local_log_file = None


class Transition(NamedTuple):
    done: jnp.ndarray
    action: jnp.ndarray
    value_env: jnp.ndarray  # denormalized (for GAE)
    value_norm: jnp.ndarray  # normalized (for PPO value clipping)
    reward_e: jnp.ndarray
    reward_i: jnp.ndarray
    reward_i_calor: jnp.ndarray
    reward_i_reconstruction: jnp.ndarray
    alive_reward: jnp.ndarray
    reward: jnp.ndarray
    log_prob: jnp.ndarray
    obs: jnp.ndarray
    next_obs: jnp.ndarray
    episode_length: jnp.ndarray
    achievement_events: jnp.ndarray
    info: jnp.ndarray


def _encode_observation(ex_state, obs, params=None):
    """Deterministic code used by reconstruction and the rarity predictor."""
    if params is None:
        params = ex_state["calor_encoder"].params
    return ex_state["calor_encoder"].apply_fn(params, obs)


def _log_one_plus_softplus(y):
    """Return log P for the Pareto-supported output P = 1 + softplus(y)."""
    return jnp.log1p(jax.nn.softplus(y))


def _normalize_predictor_latent(ex_state, latent):
    """Normalize each latent feature with statistics from previous rollouts."""
    return ewma_normalize(ex_state["calor_predictor_latent_ewma"], latent, eps=1e-6)


def _nearest_neighbor_distance(latent):
    """Exact nearest-other-code distances, evaluated in bounded row chunks."""
    count = latent.shape[0]
    chunk_size = min(PAIRWISE_CHUNK_SIZE, count)
    num_chunks = (count + chunk_size - 1) // chunk_size
    padded_count = num_chunks * chunk_size
    padded_latent = jnp.pad(latent, ((0, padded_count - count), (0, 0)))
    query_chunks = padded_latent.reshape(num_chunks, chunk_size, latent.shape[-1])
    query_indices = jnp.arange(padded_count).reshape(num_chunks, chunk_size)
    squared_norm = jnp.sum(jnp.square(latent), axis=-1)
    reference_indices = jnp.arange(count)

    def nearest_for_chunk(_, inputs):
        queries, indices = inputs
        query_norm = jnp.sum(jnp.square(queries), axis=-1)
        squared_distances = query_norm[:, None] + squared_norm[None, :] - 2.0 * (queries @ latent.T)
        squared_distances = jnp.maximum(squared_distances, 0.0)
        squared_distances = jnp.where(indices[:, None] == reference_indices[None, :], jnp.inf, squared_distances)
        return None, jnp.sqrt(jnp.min(squared_distances, axis=1))

    _, nearest_chunks = jax.lax.scan(nearest_for_chunk, None, (query_chunks, query_indices))
    return nearest_chunks.reshape(-1)[:count]


def _ordering_loss(density_ordered_y):
    """Exact all-pairs softplus ranking loss, evaluated in row chunks."""
    count = density_ordered_y.shape[0]
    chunk_size = min(PAIRWISE_CHUNK_SIZE, count)
    num_chunks = (count + chunk_size - 1) // chunk_size
    padded_count = num_chunks * chunk_size
    padded_y = jnp.pad(density_ordered_y, (0, padded_count - count))
    y_chunks = padded_y.reshape(num_chunks, chunk_size)
    row_indices = jnp.arange(padded_count).reshape(num_chunks, chunk_size)
    column_indices = jnp.arange(count)

    def loss_for_chunk(total, inputs):
        chunk_y, indices = inputs
        valid_pairs = indices[:, None] < column_indices[None, :]
        pair_losses = jax.nn.softplus(chunk_y[:, None] - density_ordered_y[None, :])
        return total + jnp.sum(jnp.where(valid_pairs, pair_losses, 0.0)), None

    loss_sum, _ = jax.lax.scan(
        loss_for_chunk,
        jnp.asarray(0.0, dtype=density_ordered_y.dtype),
        (y_chunks, row_indices),
    )
    pair_count = count * (count - 1) // 2
    return loss_sum / jnp.maximum(pair_count, 1)


def _cross_agent_minibatches(rollout, rng):
    """Make one batch row per agent after independently shuffling each trace.

    Input geometry is ``[time, agent, ...]``. The returned geometry is also
    ``[batch, agent, ...]``, but each agent independently contributes a random
    permutation of its timesteps across batches. Thus every batch contains
    exactly one sample from every agent and every rollout sample is used once.
    """
    leaves = jax.tree.leaves(rollout)
    num_steps, num_envs = leaves[0].shape[:2]
    assert all(x.shape[:2] == (num_steps, num_envs) for x in leaves)
    agent_keys = jax.random.split(rng, num_envs)
    time_permutations = jax.vmap(lambda key: jax.random.permutation(key, num_steps))(agent_keys)

    def shuffle_leaf(x):
        values_by_agent = jnp.swapaxes(x, 0, 1)
        shuffled_by_agent = jax.vmap(lambda trace, permutation: trace[permutation])(
            values_by_agent, time_permutations
        )
        return jnp.swapaxes(shuffled_by_agent, 0, 1)

    return jax.tree.map(shuffle_leaf, rollout)


def _pooled_minibatches(rollout, rng):
    """Shuffle the whole rollout as one pool, ignoring which agent produced what.

    Control condition for :func:`_cross_agent_minibatches`. A batch of ``N``
    drawn from ``N*T`` pooled transitions holds about ``T`` samples per agent,
    so temporally adjacent states of the same episode land in the same batch and
    become each other's nearest neighbors. Batch count and size are unchanged.
    """
    leaves = jax.tree.leaves(rollout)
    num_steps, num_envs = leaves[0].shape[:2]
    assert all(x.shape[:2] == (num_steps, num_envs) for x in leaves)
    permutation = jax.random.permutation(rng, num_steps * num_envs)

    def shuffle_leaf(x):
        flat = x.reshape(num_steps * num_envs, *x.shape[2:])
        return flat[permutation].reshape(num_steps, num_envs, *x.shape[2:])

    return jax.tree.map(shuffle_leaf, rollout)


def _calor_minibatches(rollout, rng, config):
    if config.get("CALOR_DECORRELATE_MINIBATCHES", True):
        return _cross_agent_minibatches(rollout, rng)
    return _pooled_minibatches(rollout, rng)


def _calor_reconstruction_target(obs, config):
    return obs


def _calor_reconstruction_diagnostics(obs, reconstruction, latent, config):
    """Break reconstruction error down by spatial and scalar observation fields."""
    obs = _calor_reconstruction_target(obs, config)
    squared_error = jnp.square(obs - reconstruction)
    grid_size = config["CALOR_GRID_H"] * config["CALOR_GRID_W"] * config["CALOR_TILE_IN"]
    map_squared_error = squared_error[..., :grid_size].reshape(
        *obs.shape[:-1], config["CALOR_GRID_H"], config["CALOR_GRID_W"], config["CALOR_TILE_IN"]
    )
    rest_squared_error = squared_error[..., grid_size:]
    inventory_size = 12 if "Classic" in config["ENV_NAME"] else 16
    inventory_squared_error = rest_squared_error[..., :inventory_size]

    return {
        "map_reconstruction_loss": jnp.mean(map_squared_error),
        "inventory_reconstruction_loss": jnp.mean(inventory_squared_error),
        "rest_reconstruction_loss": jnp.mean(rest_squared_error),
        "latent_mean": jnp.mean(latent),
        "latent_std": jnp.std(latent),
    }


def _calor_reconstruction_objective(obs, reconstruction, config):
    """Return MSE, optionally prioritizing elements with high detached error.

    Normalizing the detached weights preserves their mean scale, so enabling
    prioritization changes which elements drive the update without shrinking
    the whole codec gradient merely because most squared errors are below one.
    """
    squared_error = jnp.square(_calor_reconstruction_target(obs, config) - reconstruction)
    mse = jnp.mean(squared_error)
    if not config.get("CALOR_ERROR_WEIGHTED_RECONSTRUCTION", False):
        return mse, mse

    weights = jax.lax.stop_gradient(squared_error + EPSILON)
    weights = weights / jnp.maximum(jnp.mean(weights), EPSILON)
    objective = jnp.mean(squared_error * weights)
    return objective, mse


def _calor_predictor_losses(ex_state, latent, episode_lengths, predictor_params, config):
    """Return calibration and the latent-distance/episode-age ordering losses."""
    detached_latent = _normalize_predictor_latent(ex_state, jax.lax.stop_gradient(latent))
    y = ex_state["calor_predictor"].apply_fn(predictor_params, detached_latent)
    x = jax.nn.softplus(y)

    # Independent sorts: calibration shapes the marginal distribution of x,
    # while each ordering target assigns outputs from common to rare.
    sorted_log_reward = jnp.log1p(jnp.sort(x))

    # Match the sorted positive outputs P=1+x to Pareto plotting positions.
    # The u values are fixed empirical percentiles, not network outputs:
    # log Q_P(u) = -log(1-u)/alpha. Midpoints avoid Q_P(1)=infinity.
    count = y.shape[0]
    quantiles = (jnp.arange(count, dtype=latent.dtype) + 0.5) / count
    target_log_quantiles = -jnp.log1p(-quantiles) / config["CALOR_PARETO_SHAPE"]
    calibration_loss = jnp.mean(jnp.square(sorted_log_reward - target_log_quantiles))

    ordering_loss = jnp.asarray(0.0, dtype=y.dtype)
    nearest_distance = jnp.zeros_like(y)
    if config["CALOR_ORDERING_LOSS_WEIGHT"] != 0.0:
        nearest_distance = _nearest_neighbor_distance(detached_latent)
        density_order = jnp.argsort(nearest_distance)  # dense to sparse
        # Dense samples should have smaller predictions.
        ordering_loss = _ordering_loss(y[density_order])

    episode_length_ordering_loss = jnp.asarray(0.0, dtype=y.dtype)
    if config["CALOR_EPISODE_LENGTH_ORDERING_LOSS_WEIGHT"] != 0.0:
        episode_order = jnp.argsort(jax.lax.stop_gradient(episode_lengths))
        # Young samples should have smaller predictions. Ties retain the
        # arbitrary order induced by the shuffled minibatch and still contribute.
        episode_length_ordering_loss = _ordering_loss(y[episode_order])

    total_loss = (
        config["CALOR_CALIBRATION_LOSS_WEIGHT"] * calibration_loss
        + config["CALOR_ORDERING_LOSS_WEIGHT"] * ordering_loss
        + config["CALOR_EPISODE_LENGTH_ORDERING_LOSS_WEIGHT"] * episode_length_ordering_loss
    )
    diagnostics = {
        "calibration_loss": calibration_loss,
        "ordering_loss": ordering_loss,
        "episode_length_ordering_loss": episode_length_ordering_loss,
        "nearest_distance_mean": jnp.mean(nearest_distance),
        "nearest_distance_std": jnp.std(nearest_distance),
        "x_mean": jnp.mean(x),
        "x_max": jnp.max(x),
        "latent_mean": jnp.mean(latent),
        "latent_std": jnp.std(latent),
    }
    return total_loss, diagnostics


def _calor_losses(ex_state, obs, episode_lengths, encoder_params, decoder_params, predictor_params, config):
    """Reconstruction plus detached-code rarity ordering and Pareto calibration."""
    latent = _encode_observation(ex_state, obs, encoder_params)
    reconstruction = ex_state["calor_decoder"].apply_fn(decoder_params, latent)
    reconstruction_objective, reconstruction_loss = _calor_reconstruction_objective(obs, reconstruction, config)
    predictor_loss, diagnostics = _calor_predictor_losses(
        ex_state, latent, episode_lengths, predictor_params, config
    )

    total_loss = reconstruction_objective + predictor_loss
    diagnostics.update(
        {
            "reconstruction_loss": reconstruction_loss,
            "reconstruction_objective": reconstruction_objective,
        }
    )
    diagnostics.update(_calor_reconstruction_diagnostics(obs, reconstruction, latent, config))
    return total_loss, diagnostics


def _calor_reward(ex_state, latent):
    """Return log P; after calibration, alpha * log P = -log(1-u).

    Here u is the observation's rarity percentile under current experience,
    not a network output. Thus this is a rank-tail reward, not -log density.
    """
    predictor_latent = _normalize_predictor_latent(ex_state, jax.lax.stop_gradient(latent))
    y = ex_state["calor_predictor"].apply_fn(ex_state["calor_predictor"].params, predictor_latent)
    return _log_one_plus_softplus(y)


def _calor_reconstruction_reward(ex_state, obs, latent, config):
    """Return per-observation decoder MSE for use as curiosity reward."""
    reconstruction = ex_state["calor_decoder"].apply_fn(ex_state["calor_decoder"].params, jax.lax.stop_gradient(latent))
    squared_error = jnp.square(_calor_reconstruction_target(obs, config) - reconstruction)
    return jnp.mean(squared_error, axis=tuple(range(1, squared_error.ndim)))


def _normalize_calor_reconstruction_reward(ex_state, reconstruction_error, config):
    """RMS-normalize reconstruction MSE, scale it, and cap its contribution."""
    state = ewma_update(
        ex_state["calor_reconstruction_reward_ewma"],
        jnp.square(reconstruction_error),
        weight=config["CALOR_RECONSTRUCTION_REWARD_EWMA_DECAY"],
    )
    ex_state["calor_reconstruction_reward_ewma"] = state
    reward = (
        reconstruction_error
        / jnp.sqrt(jnp.maximum(state.mean, EPSILON))
        * config["CALOR_RECONSTRUCTION_REWARD_COEFF"]
    )
    return ex_state, jnp.minimum(reward, config["CALOR_RECONSTRUCTION_REWARD_MAX"])


def _ewma_mean_std(state):
    return state.mean, jnp.sqrt(jnp.maximum(state.var, 0.0))


def _calor_supports_live_visualization(config):
    """Return whether this run has the learned models required by the viewer."""
    return config.get("TRAIN_CALOR", False)


def _calor_method_name(config):
    if config.get("METHOD"):
        return config["METHOD"]
    parts = ["calor"]
    if config.get("CALOR_EPISODE_LENGTH_ORDERING_LOSS_WEIGHT", 0.0):
        parts.append("episode_length")
    if config.get("CALOR_CONV", False):
        parts.append("conv")
    if config.get("CALOR_ERROR_WEIGHTED_RECONSTRUCTION", False):
        parts.append("error_weighted")
    if config.get("CALOR_ALIVE_REWARD_COEFF", 0.0):
        parts.append("alive")
    if config.get("CALOR_IRON_REWARD_COEFF", 0.0):
        parts.append("iron")
    if config.get("CALOR_DIAMOND_REWARD_COEFF", 0.0):
        parts.append("diamond")
    return "_".join(parts)


def _resolve_run_paths(config):
    run_dir = config.get("RESULTS_DIR")
    if not run_dir:
        run_dir = os.path.join("results", f"{_calor_method_name(config)}_{config['SEED']}")
    config["RUN_DIR"] = run_dir
    config["SNAPSHOT_DIR"] = os.path.join(run_dir, "snapshot")
    config["METRICS_PATH"] = os.path.join(run_dir, "metrics.jsonl")
    os.makedirs(run_dir, exist_ok=True)
    return run_dir


def _validate_calor_config(config):
    if config["CALOR_LATENT_SIZE"] < 1:
        raise ValueError("--calor_latent_size must be at least 1.")
    rollout_size = config["NUM_ENVS"] * config["NUM_STEPS"]
    if config["NUM_ENVS"] < 2:
        raise ValueError("CALOR nearest-neighbor batches require --num_envs >= 2.")
    for flag, key in (("--num_minibatches", "NUM_MINIBATCHES"),):
        value = config[key]
        if value < 1 or rollout_size % value:
            raise ValueError(f"{flag} must be positive and divide NUM_ENVS * NUM_STEPS.")
    for flag, key in (
        ("--calor_codec_lr", "CALOR_CODEC_LR"),
        ("--calor_predictor_lr", "CALOR_PREDICTOR_LR"),
        ("--calor_pareto_shape", "CALOR_PARETO_SHAPE"),
    ):
        value = config[key]
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"{flag} must be finite and positive.")
    for flag, key in (
        ("--calor_density_reward_coeff", "CALOR_DENSITY_REWARD_COEFF"),
        ("--calor_calibration_loss_weight", "CALOR_CALIBRATION_LOSS_WEIGHT"),
        ("--calor_ordering_loss_weight", "CALOR_ORDERING_LOSS_WEIGHT"),
        ("--calor_episode_length_ordering_loss_weight", "CALOR_EPISODE_LENGTH_ORDERING_LOSS_WEIGHT"),
        ("--calor_reconstruction_reward_coeff", "CALOR_RECONSTRUCTION_REWARD_COEFF"),
        ("--calor_reconstruction_reward_max", "CALOR_RECONSTRUCTION_REWARD_MAX"),
    ):
        value = config[key]
        if not np.isfinite(value) or value < 0.0:
            raise ValueError(f"{flag} must be finite and nonnegative.")
    reconstruction_reward_decay = config["CALOR_RECONSTRUCTION_REWARD_EWMA_DECAY"]
    if not np.isfinite(reconstruction_reward_decay) or not 0.0 <= reconstruction_reward_decay < 1.0:
        raise ValueError("--calor_reconstruction_reward_ewma_decay must be finite and in [0, 1).")
    predictor_latent_decay = config["CALOR_PREDICTOR_LATENT_EWMA_DECAY"]
    if not np.isfinite(predictor_latent_decay) or not 0.0 <= predictor_latent_decay < 1.0:
        raise ValueError("--calor_predictor_latent_ewma_decay must be finite and in [0, 1).")
    beta_1 = config["CALOR_BETA_1"]
    if not np.isfinite(beta_1) or not 0.0 <= beta_1 < 1.0:
        raise ValueError("--calor_beta_1 must be finite and in [0, 1).")
    if (
        config["CALOR_CALIBRATION_LOSS_WEIGHT"]
        + config["CALOR_ORDERING_LOSS_WEIGHT"]
        + config["CALOR_EPISODE_LENGTH_ORDERING_LOSS_WEIGHT"]
        == 0.0
    ):
        raise ValueError("At least one CALOR predictor loss weight must be positive.")
    if config.get("CALOR_CONV", False):
        for flag, key in (
            ("--calor_grid_h", "CALOR_GRID_H"),
            ("--calor_grid_w", "CALOR_GRID_W"),
            ("--calor_tile_in", "CALOR_TILE_IN"),
        ):
            if config[key] < 1:
                raise ValueError(f"{flag} must be at least 1 when --calor_conv is enabled.")
    if config["CALOR_CODEC_UPDATE_EPOCHS"] < 1:
        raise ValueError("--calor_codec_update_epochs must be at least 1.")
def _make_calor_autoencoder(config, obs_size):
    """Build either the baseline flat MLP or the geometry-aware variant."""
    common = {
        "activation": config["ACTIVATION"],
    }
    if config.get("CALOR_CONV", False):
        grid_size = config["CALOR_GRID_H"] * config["CALOR_GRID_W"] * config["CALOR_TILE_IN"]
        if grid_size > obs_size:
            raise ValueError(
                f"The configured CALOR grid has {grid_size} features, but the observation has {obs_size}."
            )
        encoder = CALORConvEncoder(
            grid_h=config["CALOR_GRID_H"],
            grid_w=config["CALOR_GRID_W"],
            tile_in=config["CALOR_TILE_IN"],
            latent_size=config["CALOR_LATENT_SIZE"],
            latent_activation=config["CALOR_LATENT_ACTIVATION"],
            **common,
        )
        decoder = CALORConvDecoder(
            grid_h=config["CALOR_GRID_H"],
            grid_w=config["CALOR_GRID_W"],
            tile_in=config["CALOR_TILE_IN"],
            output_dim=obs_size,
            **common,
        )
    else:
        encoder = CALOREncoder(
            num_layers=config["CALOR_NUM_LAYERS"],
            latent_size=config["CALOR_LATENT_SIZE"],
            layer_size=config["CALOR_LAYER_SIZE"],
            latent_activation=config["CALOR_LATENT_ACTIVATION"],
            **common,
        )
        decoder = CALORDecoder(
            num_layers=config["CALOR_NUM_LAYERS"],
            output_dim=obs_size,
            layer_size=config["CALOR_LAYER_SIZE"],
            **common,
        )
    return encoder, decoder


def _live_checkpoint_path(config):
    return os.path.join(config["SNAPSHOT_DIR"], "live_checkpoint")


def _save_live_checkpoint_host(payload, step_scalar, config):
    step_val = int(step_scalar)
    every = config["CHECKPOINT_EVERY_UPDATES"]
    if every <= 0 or step_val < 0 or step_val % every != 0:
        return

    def _np(x):
        return np.asarray(x)

    save = {
        "update_step": step_val,
        "seed": config["SEED"],
        # Keep the whole resolved configuration so the viewer recreates the
        # exact model and reward setup used by this run. In particular, it must
        # not silently pick up newer command-line defaults for network shapes.
        "config": dict(config),
        "policy_params": flax.serialization.to_state_dict(jax.tree.map(_np, payload["policy_params"])),
        "encoder_params": flax.serialization.to_state_dict(jax.tree.map(_np, payload["encoder_params"])),
        "decoder_params": flax.serialization.to_state_dict(jax.tree.map(_np, payload["decoder_params"])),
        "predictor_params": flax.serialization.to_state_dict(jax.tree.map(_np, payload["predictor_params"])),
        "ewma_return_norm": [_np(v) for v in payload["ewma_return_norm"]],
        "calor_reconstruction_reward_ewma": [_np(v) for v in payload["calor_reconstruction_reward_ewma"]],
        "calor_predictor_latent_ewma": [_np(v) for v in payload["calor_predictor_latent_ewma"]],
    }
    ckpt_dir = _live_checkpoint_path(config)
    os.makedirs(ckpt_dir, exist_ok=True)
    final_path = os.path.join(ckpt_dir, "checkpoint.pkl")
    tmp_path = final_path + ".tmp"
    with open(tmp_path, "wb") as f:
        pickle.dump(save, f)
    os.replace(tmp_path, final_path)
    print(f"[live-checkpoint] update {step_val} -> {final_path}")


def _resolve_achievement_indices(config):
    """Derive iron/diamond achievement indices from the env's achievement enum."""
    if "Classic" in config["ENV_NAME"]:
        achievement = CraftaxClassicAchievement
    else:
        achievement = CraftaxAchievement
    config["DIAMOND_ACHIEVEMENT_INDEX"] = int(achievement.COLLECT_DIAMOND.value)
    config["IRON_ACHIEVEMENT_INDEX"] = int(achievement.COLLECT_IRON.value)


def make_train(config):
    config["NUM_UPDATES"] = config["TOTAL_TIMESTEPS"] // config["NUM_STEPS"] // config["NUM_ENVS"]
    _resolve_achievement_indices(config)
    _validate_calor_config(config)
    config["MINIBATCH_SIZE"] = config["NUM_ENVS"] * config["NUM_STEPS"] // config["NUM_MINIBATCHES"]
    config["CHECKPOINT_EVERY_UPDATES"] = max(
        1, int(config["CHECKPOINT_EVERY_STEPS"] // (config["NUM_STEPS"] * config["NUM_ENVS"]))
    )
    env = make_craftax_env_from_name(config["ENV_NAME"], not config["USE_OPTIMISTIC_RESETS"])
    env_params = env.default_params
    env = LogWrapper(env)
    if config["USE_OPTIMISTIC_RESETS"]:
        env = OptimisticResetVecEnvWrapper(
            env, num_envs=config["NUM_ENVS"], reset_ratio=min(config["OPTIMISTIC_RESET_RATIO"], config["NUM_ENVS"])
        )
    else:
        env = AutoResetEnvWrapper(env)
        env = BatchEnvWrapper(env, num_envs=config["NUM_ENVS"])

    def train(rng):
        num_actions = env.action_space(env_params).n
        if "Symbolic" in config["ENV_NAME"]:
            network = ActorCritic(num_actions, config["LAYER_SIZE"])
        else:
            network = ActorCriticConv(num_actions, config["LAYER_SIZE"])

        rng, _rng = jax.random.split(rng)
        init_x = jnp.zeros((1, *env.observation_space(env_params).shape))
        network_params = network.init(_rng, init_x)
        tx = optax.chain(
            optax.clip_by_global_norm(config["MAX_GRAD_NORM"]), optax.adam(learning_rate=config["LR"], eps=EPSILON)
        )
        train_state = TrainState.create(apply_fn=network.apply, params=network_params, tx=tx)

        ex_state = {
            "calor_encoder": None,
            "calor_decoder": None,
            "calor_predictor": None,
            "calor_reconstruction_reward_ewma": ewma_init(),
            "calor_predictor_latent_ewma": ewma_init((config["CALOR_LATENT_SIZE"],)),
            "ewma_return_norm": None,
        }

        if config["TRAIN_CALOR"]:
            obs_shape = env.observation_space(env_params).shape
            assert len(obs_shape) == 1, "Only configured for 1D Craftax observations"
            obs_shape = obs_shape[0]

            latent_size = config["CALOR_LATENT_SIZE"]
            encoder, decoder = _make_calor_autoencoder(config, obs_shape)
            rng, _rng = jax.random.split(rng)
            encoder_input = jnp.zeros((1, obs_shape))
            encoder_params = encoder.init(_rng, encoder_input)
            encoder_tx = optax.chain(
                optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
                optax.adam(
                    learning_rate=config["CALOR_CODEC_LR"],
                    b1=config["CALOR_BETA_1"],
                    eps=EPSILON,
                ),
            )
            ex_state["calor_encoder"] = TrainState.create(
                apply_fn=encoder.apply, params=encoder_params, tx=encoder_tx
            )

            rng, _rng = jax.random.split(rng)
            decoder_params = decoder.init(_rng, jnp.zeros((1, latent_size)))
            decoder_tx = optax.chain(
                optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
                optax.adam(
                    learning_rate=config["CALOR_CODEC_LR"],
                    b1=config["CALOR_BETA_1"],
                    eps=EPSILON,
                ),
            )
            ex_state["calor_decoder"] = TrainState.create(
                apply_fn=decoder.apply, params=decoder_params, tx=decoder_tx
            )

            predictor = CALORPredictor(
                layer_size=config["CALOR_LAYER_SIZE"],
                num_layers=config["CALOR_NUM_LAYERS"],
                activation=config["ACTIVATION"],
            )
            rng, _rng = jax.random.split(rng)
            predictor_params = predictor.init(_rng, jnp.zeros((1, latent_size), dtype=jnp.float32))
            predictor_tx = optax.chain(
                optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
                optax.adam(
                    learning_rate=config["CALOR_PREDICTOR_LR"],
                    eps=EPSILON,
                ),
            )
            ex_state["calor_predictor"] = TrainState.create(
                apply_fn=predictor.apply, params=predictor_params, tx=predictor_tx
            )
        ex_state["ewma_return_norm"] = ewma_init()

        # INIT ENV
        rng, reset_rng = jax.random.split(rng)
        obsv, env_state = env.reset(reset_rng, env_params)
        episode_lengths = jnp.zeros((config["NUM_ENVS"],), dtype=jnp.int32)

        # TRAIN LOOP
        def _update_step(runner_state, unused):
            # COLLECT TRAJECTORIES
            def _env_step(runner_state, unused):
                train_state, env_state, last_obs, episode_lengths, ex_state, rng, update_step = runner_state

                # SELECT ACTION
                rng, _rng = jax.random.split(rng)
                pi, value_norm = network.apply(train_state.params, last_obs)

                # To force random actions use:
                # num_actions = pi.logits.shape[-1]
                # uniform_logit = jnp.log(1.0 / num_actions)
                # uniform_logits = jnp.full_like(pi.logits, uniform_logit)
                # pi = distrax.Categorical(logits=uniform_logits)

                action = pi.sample(seed=_rng)
                log_prob = pi.log_prob(action)
                value_env = ewma_denormalize(ex_state["ewma_return_norm"], value_norm)

                # STEP ENV
                diamond_bonus = jnp.zeros(config["NUM_ENVS"])
                iron_bonus = jnp.zeros(config["NUM_ENVS"])

                old_achievements = env_state.env_state.achievements

                rng, step_rng = jax.random.split(rng)
                obsv, env_state, reward_e, done, info = env.step(step_rng, env_state, action, env_params)

                new_achievements = env_state.env_state.achievements
                achievement_events = new_achievements > old_achievements
                if config["CALOR_DIAMOND_REWARD_COEFF"] > 0:
                    diamond_event = jnp.logical_or(
                        achievement_events[:, config["DIAMOND_ACHIEVEMENT_INDEX"]],
                        info["Achievements/collect_diamond"] > 0,
                    )
                    diamond_bonus = diamond_event.astype(jnp.float32) * config["CALOR_DIAMOND_REWARD_COEFF"]
                if config["CALOR_IRON_REWARD_COEFF"] > 0:
                    iron_event = jnp.logical_or(
                        achievement_events[:, config["IRON_ACHIEVEMENT_INDEX"]], info["Achievements/collect_iron"] > 0
                    )
                    iron_bonus = iron_event.astype(jnp.float32) * config["CALOR_IRON_REWARD_COEFF"]

                if not config["SUPERVISED"]:
                    reward_e = reward_e * 0
                else:
                    reward_e = reward_e * config["EXTRINSIC_REWARD_SCALE"]
                reward_e = reward_e + diamond_bonus + iron_bonus
                alive_reward = jnp.zeros(config["NUM_ENVS"])

                reward_i = jnp.zeros(config["NUM_ENVS"])
                reward_i_calor = jnp.zeros(config["NUM_ENVS"])
                reward_i_reconstruction = jnp.zeros(config["NUM_ENVS"])
                if config["TRAIN_CALOR"]:
                    latent_obs = _encode_observation(ex_state, last_obs)
                    reward_i_calor = (
                        _calor_reward(ex_state, latent_obs)
                        * config["CALOR_PARETO_SHAPE"]
                        * config["CALOR_DENSITY_REWARD_COEFF"]
                    )
                    reconstruction_error = _calor_reconstruction_reward(ex_state, last_obs, latent_obs, config)
                    ex_state, reward_i_reconstruction = _normalize_calor_reconstruction_reward(
                        ex_state, reconstruction_error, config
                    )
                    reward_i = reward_i_calor + reward_i_reconstruction

                if config["CALOR_ALIVE_REWARD_COEFF"] != 0:
                    alive_reward = (1.0 - done.astype(jnp.float32)) * config["CALOR_ALIVE_REWARD_COEFF"]
                    reward_i = reward_i + alive_reward

                reward = reward_e + reward_i

                transition = Transition(
                    done=done,
                    action=action,
                    value_env=value_env,
                    value_norm=value_norm,
                    reward=reward,
                    reward_i=reward_i,
                    reward_i_calor=reward_i_calor,
                    reward_i_reconstruction=reward_i_reconstruction,
                    alive_reward=alive_reward,
                    reward_e=reward_e,
                    log_prob=log_prob,
                    obs=last_obs,
                    next_obs=obsv,
                    episode_length=episode_lengths,
                    achievement_events=achievement_events,
                    info=info,
                )
                episode_lengths = jnp.where(done, 0, episode_lengths + 1)
                runner_state = (train_state, env_state, obsv, episode_lengths, ex_state, rng, update_step)
                return runner_state, transition

            runner_state, traj_batch = jax.lax.scan(_env_step, runner_state, None, config["NUM_STEPS"])

            train_state, env_state, last_obs, episode_lengths, ex_state, rng, update_step = runner_state
            _, last_val_norm = network.apply(train_state.params, last_obs)
            last_val_env = ewma_denormalize(ex_state["ewma_return_norm"], last_val_norm)

            def _calculate_gae(traj_batch, last_val_env):
                def _get_advantages(gae_and_next_value, transition):
                    gae, next_value_env = gae_and_next_value
                    done, value_env, reward = (transition.done, transition.value_env, transition.reward)
                    delta = reward + config["GAMMA"] * next_value_env * (1 - done) - value_env
                    gae = delta + config["GAMMA"] * config["GAE_LAMBDA"] * (1 - done) * gae
                    return (gae, value_env), gae

                _, advantages = jax.lax.scan(
                    _get_advantages, (jnp.zeros_like(last_val_env), last_val_env), traj_batch, reverse=True, unroll=16
                )
                targets_env = advantages + traj_batch.value_env
                return advantages, targets_env

            advantages, targets_env = _calculate_gae(traj_batch, last_val_env)

            ex_state["ewma_return_norm"] = ewma_update(
                ex_state["ewma_return_norm"], targets_env, weight=config["EWMA_RETURN_NORM_WEIGHT"]
            )
            targets_norm = ewma_normalize(ex_state["ewma_return_norm"], targets_env)

            # UPDATE NETWORK
            def _update_epoch(update_state, unused):
                def _update_minbatch(train_state, batch_info):
                    traj_batch, advantages, targets_norm = batch_info

                    # Policy/value network
                    def _loss_fn(params, traj_batch, gae, targets_norm):
                        # RERUN NETWORK
                        pi, value_norm = network.apply(params, traj_batch.obs)
                        log_prob = pi.log_prob(traj_batch.action)

                        # CALCULATE VALUE LOSS
                        value_pred_clipped = traj_batch.value_norm + (value_norm - traj_batch.value_norm).clip(
                            -config["CLIP_EPS"], config["CLIP_EPS"]
                        )
                        value_losses = jnp.square(value_norm - targets_norm)
                        value_losses_clipped = jnp.square(value_pred_clipped - targets_norm)
                        value_loss = 0.5 * jnp.maximum(value_losses, value_losses_clipped).mean()

                        ratio = jnp.exp(log_prob - traj_batch.log_prob)
                        gae = (gae - gae.mean()) / jnp.maximum(gae.std(), EPSILON)
                        loss_actor1 = ratio * gae
                        loss_actor2 = jnp.clip(ratio, 1.0 - config["CLIP_EPS"], 1.0 + config["CLIP_EPS"]) * gae
                        loss_actor = -jnp.minimum(loss_actor1, loss_actor2)
                        loss_actor = loss_actor.mean()
                        entropy = pi.entropy().mean()

                        total_loss = loss_actor + config["VF_COEF"] * value_loss - config["ENT_COEF"] * entropy
                        return total_loss, (value_loss, loss_actor, entropy)

                    grad_fn = jax.value_and_grad(_loss_fn, has_aux=True)
                    with jax.named_scope("ppo_agent_training"):
                        total_loss, grads = grad_fn(train_state.params, traj_batch, advantages, targets_norm)
                        train_state = train_state.apply_gradients(grads=grads)

                    losses = (total_loss, 0)
                    return train_state, losses

                train_state, traj_batch, advantages, targets_norm, rng = update_state
                rng, _rng = jax.random.split(rng)
                batch_size = config["MINIBATCH_SIZE"] * config["NUM_MINIBATCHES"]
                assert (
                    batch_size == config["NUM_STEPS"] * config["NUM_ENVS"]
                ), "batch size must be equal to number of steps * number of envs"
                permutation = jax.random.permutation(_rng, batch_size)
                batch = (traj_batch, advantages, targets_norm)
                batch = jax.tree.map(lambda x: x.reshape((batch_size,) + x.shape[2:]), batch)
                shuffled_batch = jax.tree.map(lambda x: jnp.take(x, permutation, axis=0), batch)
                minibatches = jax.tree.map(
                    lambda x: jnp.reshape(x, [config["NUM_MINIBATCHES"], -1] + list(x.shape[1:])), shuffled_batch
                )
                train_state, losses = jax.lax.scan(_update_minbatch, train_state, minibatches)
                update_state = (train_state, traj_batch, advantages, targets_norm, rng)
                return update_state, losses

            update_state = (train_state, traj_batch, advantages, targets_norm, rng)
            update_state, loss_info = jax.lax.scan(_update_epoch, update_state, None, config["UPDATE_EPOCHS"])

            train_state = update_state[0]
            metric = jax.tree.map(
                lambda x: (x * traj_batch.info["returned_episode"]).sum()
                / jnp.maximum(traj_batch.info["returned_episode"].sum(), 1),
                traj_batch.info,
            )
            return_ewma_mean, return_ewma_std = _ewma_mean_std(ex_state["ewma_return_norm"])
            metric["return_ewma_mean"] = return_ewma_mean
            metric["return_ewma_std"] = return_ewma_std
            metric["reconstruction_reward_ewma_rms"] = jnp.sqrt(
                jnp.maximum(ex_state["calor_reconstruction_reward_ewma"].mean, 0.0)
            )
            metric["targets_env_mean"] = jnp.mean(targets_env)
            metric["targets_env_std"] = jnp.std(targets_env)
            metric["calor_episode_length_mean"] = jnp.mean(traj_batch.episode_length)
            metric["calor_episode_length_std"] = jnp.std(traj_batch.episode_length)
            metric["calor_episode_length_min"] = jnp.min(traj_batch.episode_length)
            metric["calor_episode_length_max"] = jnp.max(traj_batch.episode_length)

            rng = update_state[-1]

            def _update_calor_epoch(update_state, unused):
                def _update_codec_minibatch(ex_state, obs):
                    def reconstruction_loss_fn(encoder_params, decoder_params):
                        latent = _encode_observation(ex_state, obs, encoder_params)
                        reconstruction = ex_state["calor_decoder"].apply_fn(decoder_params, latent)
                        objective, _ = _calor_reconstruction_objective(obs, reconstruction, config)
                        return objective

                    reconstruction_grad_fn = jax.value_and_grad(reconstruction_loss_fn, argnums=(0, 1))
                    _, (encoder_grad, decoder_grad) = reconstruction_grad_fn(
                        ex_state["calor_encoder"].params,
                        ex_state["calor_decoder"].params,
                    )
                    ex_state["calor_encoder"] = ex_state["calor_encoder"].apply_gradients(grads=encoder_grad)
                    ex_state["calor_decoder"] = ex_state["calor_decoder"].apply_gradients(grads=decoder_grad)
                    return ex_state, None

                def _update_calor_minibatch(ex_state, batch):
                    obs, sampled_episode_lengths = batch

                    def loss_fn(encoder_params, decoder_params, predictor_params):
                        return _calor_losses(
                            ex_state,
                            obs,
                            sampled_episode_lengths,
                            encoder_params,
                            decoder_params,
                            predictor_params,
                            config,
                        )

                    grad_fn = jax.value_and_grad(loss_fn, has_aux=True, argnums=(0, 1, 2))
                    (total_loss, aux), grads = grad_fn(
                        ex_state["calor_encoder"].params,
                        ex_state["calor_decoder"].params,
                        ex_state["calor_predictor"].params,
                    )
                    encoder_grad, decoder_grad, predictor_grad = grads
                    losses = {
                        "calor_total_loss": total_loss,
                        **{f"calor_{key}": value for key, value in aux.items()},
                    }
                    ex_state["calor_encoder"] = ex_state["calor_encoder"].apply_gradients(grads=encoder_grad)
                    ex_state["calor_decoder"] = ex_state["calor_decoder"].apply_gradients(grads=decoder_grad)
                    ex_state["calor_predictor"] = ex_state["calor_predictor"].apply_gradients(grads=predictor_grad)
                    return ex_state, losses

                ex_state, traj_batch, rng = update_state
                for _ in range(config["CALOR_CODEC_UPDATE_EPOCHS"] - 1):
                    rng, permutation_rng = jax.random.split(rng)
                    codec_minibatches = _calor_minibatches(traj_batch.obs, permutation_rng, config)
                    ex_state, _ = jax.lax.scan(_update_codec_minibatch, ex_state, codec_minibatches)

                rng, permutation_rng = jax.random.split(rng)
                minibatches = _calor_minibatches(
                    (traj_batch.obs, traj_batch.episode_length), permutation_rng, config
                )
                ex_state, losses = jax.lax.scan(_update_calor_minibatch, ex_state, minibatches)
                return (ex_state, traj_batch, rng), losses

            if config["TRAIN_CALOR"]:
                ex_update_state = (ex_state, traj_batch, rng)
                ex_update_state, ex_loss = jax.lax.scan(
                    _update_calor_epoch, ex_update_state, None, config["EXPLORATION_UPDATE_EPOCHS"]
                )
                ex_state, traj_batch, rng = ex_update_state
                stats_latent = jax.lax.stop_gradient(_encode_observation(ex_state, traj_batch.obs))
                stats_axes = tuple(range(stats_latent.ndim - 1))
                ex_state["calor_predictor_latent_ewma"] = ewma_update(
                    ex_state["calor_predictor_latent_ewma"],
                    stats_latent,
                    weight=config["CALOR_PREDICTOR_LATENT_EWMA_DECAY"],
                    axis=stats_axes,
                )
                for key, values in ex_loss.items():
                    metric[key] = values.mean()
                flat_reward_i = traj_batch.reward_i.reshape(-1)
                metric["reward_i"] = flat_reward_i.mean()
                metric["reward_i_std"] = flat_reward_i.std()
                metric["reward_i_max"] = flat_reward_i.max()
                metric["reward_e"] = traj_batch.reward_e.mean()
                flat_reward_i_calor = traj_batch.reward_i_calor.reshape(-1)
                metric["reward_i_calor"] = flat_reward_i_calor.mean()
                metric["reward_i_calor_std"] = flat_reward_i_calor.std()
                flat_reward_i_reconstruction = traj_batch.reward_i_reconstruction.reshape(-1)
                metric["reward_i_reconstruction"] = flat_reward_i_reconstruction.mean()
                metric["reward_i_reconstruction_std"] = flat_reward_i_reconstruction.std()
                metric["reward_i_reconstruction_max"] = flat_reward_i_reconstruction.max()

            if config["DEBUG"] and config["USE_WANDB"]:

                def callback(metric, update_step):
                    to_log = create_log_dict(metric, config)
                    _add_extra_scalar_metrics(to_log, metric)
                    _batch_log_and_release(update_step, to_log, config)

                jax.debug.callback(callback, metric, update_step)

            if config["DEBUG"]:

                def local_callback(metric, update_step):
                    _local_log_callback(metric, update_step, config)

                jax.debug.callback(local_callback, metric, update_step)

            if _calor_supports_live_visualization(config) and config["SAVE_POLICY"]:

                def _checkpoint_callback(payload, step_scalar):
                    _save_live_checkpoint_host(payload, step_scalar, config)

                ckpt_payload = {
                    "policy_params": train_state.params,
                    "encoder_params": ex_state["calor_encoder"].params,
                    "decoder_params": ex_state["calor_decoder"].params,
                    "predictor_params": ex_state["calor_predictor"].params,
                    "ewma_return_norm": ex_state["ewma_return_norm"],
                    "calor_reconstruction_reward_ewma": ex_state["calor_reconstruction_reward_ewma"],
                    "calor_predictor_latent_ewma": ex_state["calor_predictor_latent_ewma"],
                }
                jax.debug.callback(_checkpoint_callback, ckpt_payload, update_step)

            runner_state = (
                train_state,
                env_state,
                last_obs,
                episode_lengths,
                ex_state,
                rng,
                update_step + 1,
            )
            return runner_state, None

        rng, _rng = jax.random.split(rng)
        runner_state = (train_state, env_state, obsv, episode_lengths, ex_state, _rng, 0)
        runner_state, _ = jax.lax.scan(_update_step, runner_state, None, config["NUM_UPDATES"])
        return {"runner_state": runner_state}

    return train


def run_ppo(config):
    config = {k.upper(): v for k, v in config.__dict__.items()}

    if not 0 <= config["PROFILE_PORT"] <= 65535:
        raise ValueError("--profile_port must be between 0 and 65535.")
    profiler_server = None
    if config["PROFILE_PORT"] > 0:
        profiler_server = jax.profiler.start_server(config["PROFILE_PORT"])
        print(f"JAX profiler server listening on port {config['PROFILE_PORT']}.")
        print("The capture command requires the optional `xprof` package.")
        print(
            "Capture a steady-state window with: "
            f"python -m jax.collect_profile {config['PROFILE_PORT']} 5000 --log_dir /tmp/jax-profile"
        )

    run_dir = _resolve_run_paths(config)
    print(f"Run directory: {run_dir}")

    if config["USE_WANDB"]:
        wandb.init(
            project=config["WANDB_PROJECT"],
            entity=config["WANDB_ENTITY"],
            config=config,
            name=config.get("WANDB_NAME", "unknown"),
        )

    rng = jax.random.PRNGKey(config["SEED"])
    rngs = jax.random.split(rng, config["NUM_REPEATS"])

    # Initialize local metrics logging (metrics.jsonl in the run directory)
    if config["DEBUG"]:
        _init_local_log(config["METRICS_PATH"])

    train_jit = jax.jit(make_train(config))
    train_vmap = jax.vmap(train_jit)

    print("Compiling the JAX training graph", flush=True)
    t0 = time.time()
    out = train_vmap(rngs)
    t1 = time.time()
    total_time = t1 - t0
    sps = config["TOTAL_TIMESTEPS"] / total_time
    print("Time to run experiment", total_time)
    print("SPS: ", sps)

    # Write run summary
    if config["DEBUG"]:
        summary_path = os.path.join(config["RUN_DIR"], "run_summary.json")
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "total_time": total_time,
                    "sps": sps,
                    "seed": config["SEED"],
                    "total_timesteps": config["TOTAL_TIMESTEPS"],
                    "num_updates": config["NUM_UPDATES"],
                },
                f,
                indent=2,
            )
        _close_local_log()
    if config["SAVE_POLICY"]:
        train_states = out["runner_state"][0]
        train_state = jax.tree.map(lambda x: x[0], train_states)
        orbax_checkpointer = PyTreeCheckpointer()
        options = CheckpointManagerOptions(max_to_keep=1, create=True)
        path = os.path.join(os.getcwd(), config["SNAPSHOT_DIR"], "policies")
        checkpoint_manager = CheckpointManager(path, orbax_checkpointer, options)
        save_args = orbax_utils.save_args_from_target(train_state)
        checkpoint_manager.save(int(config["TOTAL_TIMESTEPS"]), train_state, save_kwargs={"save_args": save_args})
        print(f"Saved policy to {path}")


def play_policy(config):
    """Load a saved policy and run it interactively."""
    config = {k.upper(): v for k, v in config.__dict__.items()}
    seed = config["SEED"]
    _resolve_run_paths(config)
    policy_path = os.path.join(os.getcwd(), config["SNAPSHOT_DIR"], "policies")
    if not os.path.exists(policy_path):
        print(f"No saved policy found at {policy_path}")
        sys.exit(1)

    is_symbolic = "Symbolic" in config["ENV_NAME"]

    if config["ENV_NAME"] == "Craftax-Classic-Symbolic-v1":
        env = CraftaxClassicSymbolicEnv(CraftaxClassicSymbolicEnv.default_static_params())
        Action = CraftaxClassicAction
        Achievement = CraftaxClassicAchievement
        CraftaxRenderer = CraftaxClassicRenderer
    elif config["ENV_NAME"] == "Craftax-Symbolic-v1":
        env = CraftaxSymbolicEnv(CraftaxSymbolicEnv.default_static_params())
        Action = CraftaxAction
        Achievement = CraftaxAchievement
        CraftaxRenderer = CraftaxModernRenderer
    elif config["ENV_NAME"] == "Craftax-Classic-Pixels-v1":
        env = CraftaxClassicPixelsEnv(CraftaxClassicPixelsEnv.default_static_params())
        Action = CraftaxClassicAction
        Achievement = CraftaxClassicAchievement
        CraftaxRenderer = CraftaxClassicRenderer
    elif config["ENV_NAME"] == "Craftax-Pixels-v1":
        env = CraftaxPixelsEnv(CraftaxPixelsEnv.default_static_params())
        Action = CraftaxAction
        Achievement = CraftaxAchievement
        CraftaxRenderer = CraftaxModernRenderer
    else:
        raise ValueError(f"Unknown env: {config['ENV_NAME']}")

    env = AutoResetEnvWrapper(env)
    env_params = env.default_params

    num_actions = len(Action)
    if is_symbolic:
        network = ActorCritic(num_actions, config["LAYER_SIZE"])
    else:
        network = ActorCriticConv(num_actions, config["LAYER_SIZE"])

    config["NUM_ENVS"] = 1
    init_x = jnp.zeros((1, *env.observation_space(env_params).shape))
    rng = jax.random.PRNGKey(seed)
    rng, _rng = jax.random.split(rng)
    network_params = network.init(_rng, init_x)

    tx = optax.chain(optax.clip_by_global_norm(config["MAX_GRAD_NORM"]), optax.adam(config["LR"], eps=EPSILON))
    train_state = TrainState.create(apply_fn=network.apply, params=network_params, tx=tx)

    orbax_checkpointer = PyTreeCheckpointer()
    options = CheckpointManagerOptions(max_to_keep=1, create=True)
    checkpoint_manager = CheckpointManager(policy_path, orbax_checkpointer, options)
    train_state = checkpoint_manager.restore(int(config["TOTAL_TIMESTEPS"]), items=train_state)
    print(f"Loaded policy from {policy_path} (seed={seed})")

    rng, reset_rng = jax.random.split(rng)
    obs, env_state = env.reset(key=reset_rng)

    renderer = CraftaxRenderer(env, env_params, pixel_render_size=1)
    renderer.render(env_state)
    renderer.update()

    iron_idx = Achievement.COLLECT_IRON.value
    diamond_idx = Achievement.COLLECT_DIAMOND.value

    prompt = (
        "step [enter=agent, <n>=force action n, a=run to next achievement, "
        "i=run to iron, d=run to diamond, q=quit]: "
    )

    while not renderer.is_quit_requested():
        cmd = input(prompt).strip().lower()
        if cmd == "q":
            break

        skip_mode = cmd in ("a", "i", "d")
        forced_action = None
        if cmd == "":
            forced_action = None  # use the agent's action
        elif cmd.isdigit():
            forced_action = int(cmd)
            if not 0 <= forced_action < num_actions:
                print(f"Invalid action {forced_action}; valid range 0-{num_actions - 1}")
                continue
        elif not skip_mode:
            print(f"Unknown command: {cmd!r}")
            continue

        skip_steps = 0
        while True:
            if forced_action is not None:
                action = jnp.array(forced_action)
            else:
                pi, _value = network.apply(train_state.params, jnp.expand_dims(obs, axis=0))
                rng, _rng = jax.random.split(rng)
                action = pi.sample(seed=_rng)[0]

            rng, step_rng = jax.random.split(rng)
            old_achievements = env_state.achievements
            obs, env_state, _reward, done, _info = env.step(step_rng, env_state, action, env_params)
            new_achievements = env_state.achievements
            gained = [i for i in range(len(old_achievements)) if old_achievements[i] == 0 and new_achievements[i] == 1]
            skip_steps += 1

            stop = True
            if skip_mode:
                stop = bool(done) and skip_steps > 10000
                if cmd == "a" and gained:
                    stop = True
                elif cmd == "i" and bool(new_achievements[iron_idx]):
                    stop = True
                elif cmd == "d" and bool(new_achievements[diamond_idx]):
                    stop = True

            if stop:
                for i in gained:
                    print(f"{Achievement(i).name} ({int(new_achievements.sum())}/{len(Achievement)})")
                if done:
                    print("\n")
                break

        renderer.render(env_state)
        renderer.update()


def _features_to_tile_image(features, grid_h, grid_w, features_per_tile, vmin=None, vmax=None):
    """Lay a flattened grid of per-tile features out as RGB tile blocks."""
    tiles = np.asarray(features, dtype=np.float32).reshape(grid_h * grid_w, features_per_tile)
    if vmin is None:
        vmin = float(tiles.min())
    if vmax is None:
        vmax = float(tiles.max())
    value_range = max(vmax - vmin, EPSILON)
    normalized = ((tiles - vmin) / value_range).clip(0.0, 1.0)

    pixels_per_tile = int(np.ceil(features_per_tile / 3))
    side = int(np.ceil(np.sqrt(pixels_per_tile)))
    image = np.zeros((grid_h * side, grid_w * side, 3), dtype=np.float32)
    for tile_index, tile in enumerate(normalized):
        block = np.zeros((side * side * 3,), dtype=np.float32)
        block[:features_per_tile] = tile
        grid_row, grid_col = divmod(tile_index, grid_w)
        image[grid_row * side : (grid_row + 1) * side, grid_col * side : (grid_col + 1) * side] = block.reshape(
            side, side, 3
        )
    return image


def _features_to_gray_strip(features, width, vmin=None, vmax=None, row_height=3):
    """Pack a flat feature vector into a grayscale strip of a fixed width."""
    features = np.asarray(features, dtype=np.float32).reshape(-1)
    if features.size == 0:
        return np.zeros((0, width, 3), dtype=np.float32)
    if vmin is None:
        vmin = float(features.min())
    if vmax is None:
        vmax = float(features.max())
    value_range = max(vmax - vmin, EPSILON)
    normalized = ((features - vmin) / value_range).clip(0.0, 1.0)
    rows = int(np.ceil(features.size / width))
    strip = np.zeros((rows * width,), dtype=np.float32)
    strip[: features.size] = normalized
    strip = np.repeat(strip.reshape(rows, width), row_height, axis=0)
    return np.repeat(strip[..., None], 3, axis=-1)


def _compose_observation_image(
    tile_features,
    rest_features,
    grid_h,
    grid_w,
    tile_in,
    tile_vmin=None,
    tile_vmax=None,
    rest_vmin=None,
    rest_vmax=None,
):
    """Compose the spatial tile grid with non-spatial features below it."""
    tile_image = _features_to_tile_image(tile_features, grid_h, grid_w, tile_in, tile_vmin, tile_vmax)
    rest_image = _features_to_gray_strip(rest_features, tile_image.shape[1], rest_vmin, rest_vmax)
    if rest_image.shape[0] == 0:
        return tile_image
    separator = np.zeros((1, tile_image.shape[1], 3), dtype=np.float32)
    return np.concatenate([tile_image, separator, rest_image], axis=0)


def _vector_to_square_image(features):
    """Lay a flat feature vector into the smallest enclosing square."""
    vector = np.asarray(features, dtype=np.float32).reshape(-1)
    side = max(1, int(np.ceil(np.sqrt(vector.size))))
    image = np.full((side * side,), np.nan, dtype=np.float32)
    image[: vector.size] = vector
    return image.reshape(side, side)


def _checkpoint_ewma_state(checkpoint, key):
    return EwmaState(*(jnp.asarray(value) for value in checkpoint[key]))


def play_calor(config):
    """Visualize a CALOR checkpoint and its exact reward scales."""
    import matplotlib

    _print_visualize_controls()

    config = {key.upper(): value for key, value in config.__dict__.items()}
    if config["SEED"] is None and not config.get("RESULTS_DIR"):
        print("--visualize requires either --results_dir or --seed")
        sys.exit(1)

    _resolve_run_paths(config)
    checkpoint_path = os.path.join(_live_checkpoint_path(config), "checkpoint.pkl")
    if not os.path.exists(checkpoint_path):
        print(f"No live checkpoint found at {checkpoint_path}")
        sys.exit(1)
    with open(checkpoint_path, "rb") as file:
        checkpoint = pickle.load(file)

    config.update({key.upper(): value for key, value in checkpoint["config"].items()})
    if "Symbolic" not in config["ENV_NAME"]:
        print("--visualize only supports symbolic (1D) observations.")
        sys.exit(1)
    seed = config["SEED"] if config["SEED"] is not None else checkpoint["seed"]
    print(f"Loaded live checkpoint from {checkpoint_path} (seed={seed}, saved at update {checkpoint['update_step']})")

    if config["ENV_NAME"] == "Craftax-Classic-Symbolic-v1":
        env = CraftaxClassicSymbolicEnv(CraftaxClassicSymbolicEnv.default_static_params())
        Action = CraftaxClassicAction
        Achievement = CraftaxClassicAchievement
        pixel_render_fn = make_craftax_classic_pixel_renderer(BLOCK_PIXEL_SIZE_HUMAN_CLASSIC)
        block_pixel_size = BLOCK_PIXEL_SIZE_HUMAN_CLASSIC
    elif config["ENV_NAME"] == "Craftax-Symbolic-v1":
        env = CraftaxSymbolicEnv(CraftaxSymbolicEnv.default_static_params())
        Action = CraftaxAction
        Achievement = CraftaxAchievement
        pixel_render_fn = make_craftax_modern_pixel_renderer(BLOCK_PIXEL_SIZE_HUMAN_MODERN)
        block_pixel_size = BLOCK_PIXEL_SIZE_HUMAN_MODERN
    else:
        raise ValueError(f"play_calor: unsupported env {config['ENV_NAME']}")

    env = AutoResetEnvWrapper(env)
    env_params = env.default_params
    obs_size = env.observation_space(env_params).shape[0]
    num_actions = len(Action)
    latent_size = config["CALOR_LATENT_SIZE"]

    rng = jax.random.PRNGKey(seed)
    network = ActorCritic(num_actions, config["LAYER_SIZE"])
    encoder_net, decoder_net = _make_calor_autoencoder(config, obs_size)
    rng, init_rng = jax.random.split(rng)
    policy_target = network.init(init_rng, jnp.zeros((1, obs_size)))
    policy_params = flax.serialization.from_state_dict(policy_target, checkpoint["policy_params"])

    rng, init_rng = jax.random.split(rng)
    encoder_target = encoder_net.init(init_rng, jnp.zeros((1, obs_size)))
    encoder_params = flax.serialization.from_state_dict(encoder_target, checkpoint["encoder_params"])

    rng, init_rng = jax.random.split(rng)
    decoder_target = decoder_net.init(init_rng, jnp.zeros((1, latent_size)))
    decoder_params = flax.serialization.from_state_dict(decoder_target, checkpoint["decoder_params"])

    predictor_net = CALORPredictor(
        layer_size=config["CALOR_LAYER_SIZE"], num_layers=config["CALOR_NUM_LAYERS"], activation=config["ACTIVATION"]
    )
    rng, init_rng = jax.random.split(rng)
    predictor_target = predictor_net.init(init_rng, jnp.zeros((1, latent_size), dtype=jnp.float32))
    predictor_params = flax.serialization.from_state_dict(predictor_target, checkpoint["predictor_params"])

    dummy_tx = optax.adam(config["CALOR_CODEC_LR"])
    ex_state = {
        "calor_encoder": TrainState.create(apply_fn=encoder_net.apply, params=encoder_params, tx=dummy_tx),
        "calor_decoder": TrainState.create(apply_fn=decoder_net.apply, params=decoder_params, tx=dummy_tx),
        "calor_predictor": TrainState.create(apply_fn=predictor_net.apply, params=predictor_params, tx=dummy_tx),
        "calor_predictor_latent_ewma": (
            _checkpoint_ewma_state(checkpoint, "calor_predictor_latent_ewma")
            if "calor_predictor_latent_ewma" in checkpoint
            else ewma_init((latent_size,))
        ),
    }
    return_ewma = _checkpoint_ewma_state(checkpoint, "ewma_return_norm")
    reconstruction_reward_ewma = _checkpoint_ewma_state(checkpoint, "calor_reconstruction_reward_ewma")

    @jax.jit
    def _agent_step(obs_batch, key):
        pi, value_norm = network.apply(policy_params, obs_batch)
        action = pi.sample(seed=key)
        latent = _encode_observation(ex_state, obs_batch)
        predictor_latent = _normalize_predictor_latent(ex_state, latent)
        y = ex_state["calor_predictor"].apply_fn(predictor_params, predictor_latent)
        x = jax.nn.softplus(y)
        calor_reward = (
            _log_one_plus_softplus(y)
            * config["CALOR_PARETO_SHAPE"]
            * config["CALOR_DENSITY_REWARD_COEFF"]
        )
        reconstruction = ex_state["calor_decoder"].apply_fn(decoder_params, latent)
        reconstruction_error = jnp.mean(jnp.square(obs_batch - reconstruction), axis=-1)
        reconstruction_reward = (
            reconstruction_error
            / jnp.sqrt(jnp.maximum(reconstruction_reward_ewma.mean, EPSILON))
            * config["CALOR_RECONSTRUCTION_REWARD_COEFF"]
        )
        reconstruction_reward = jnp.minimum(
            reconstruction_reward, config["CALOR_RECONSTRUCTION_REWARD_MAX"]
        )
        total_reward = calor_reward + reconstruction_reward
        if config["CALOR_ALIVE_REWARD_COEFF"] != 0:
            total_reward = total_reward + config["CALOR_ALIVE_REWARD_COEFF"]
        return {
            "action": action,
            "value_norm": value_norm,
            "value_env": ewma_denormalize(return_ewma, value_norm),
            "latent": latent,
            "reconstruction": reconstruction,
            "x": x,
            "calor_reward": calor_reward,
            "reconstruction_reward": reconstruction_reward,
            "total_reward": total_reward,
        }

    try:
        matplotlib.use("TkAgg")
    except Exception:
        pass
    plt.ion()
    figure, axes = plt.subplots(2, 3, figsize=(13, 8))
    figure.suptitle("CALOR visualization (type a command in the terminal to step)")
    titles = (
        "observation",
        "reconstruction",
        "absolute error",
        "latent encoding",
        "Pareto x / intrinsic reward",
        "game",
    )
    handles = [None] * 6
    for axis, title in zip(axes.flat, titles):
        axis.set_title(title, fontsize=10)
        axis.axis("off")
    scalar_cmap = plt.get_cmap("viridis").copy()
    scalar_cmap.set_bad(color=(0.15, 0.15, 0.15))
    reward_cmap = plt.get_cmap("coolwarm")
    # Keep visualization output beside the checkpoint that was actually
    # selected, even if the run directory has since been moved.
    image_save_dir = os.path.dirname(checkpoint_path)
    render_game = jax.jit(pixel_render_fn)

    grid_h = config["CALOR_GRID_H"]
    grid_w = config["CALOR_GRID_W"]
    tile_in = config["CALOR_TILE_IN"]
    tile_feature_count = grid_h * grid_w * tile_in
    if tile_feature_count > obs_size:
        raise ValueError(
            "The visualization layout requires "
            f"{tile_feature_count} tile features, but the observation has "
            f"only {obs_size}. Check --calor_grid_h, --calor_grid_w, and "
            "--calor_tile_in."
        )

    rng, reset_rng = jax.random.split(rng)
    obs, env_state = env.reset(key=reset_rng)
    step_index = 0
    iron_index = Achievement.COLLECT_IRON.value
    diamond_index = Achievement.COLLECT_DIAMOND.value
    while True:
        obs_batch = jnp.expand_dims(obs, axis=0)
        rng, action_rng = jax.random.split(rng)
        output = _agent_step(obs_batch, action_rng)

        obs_array = np.asarray(obs)
        reconstruction_array = np.asarray(output["reconstruction"][0])
        error_array = np.abs(obs_array - reconstruction_array)
        latent_array = np.asarray(output["latent"][0])
        x_value = float(output["x"][0])
        intrinsic_reward = float(output["total_reward"][0])
        calor_reward = float(output["calor_reward"][0])
        reconstruction_reward = float(output["reconstruction_reward"][0])
        reward_pixels = np.asarray(
            [[x_value, calor_reward, reconstruction_reward, intrinsic_reward]], dtype=np.float32
        )

        print(
            f"step {step_index:5d} | action={Action(int(output['action'][0])).name:<18} "
            f"value={float(output['value_env'][0]):+.3f} "
            f"(norm {float(output['value_norm'][0]):+.3f}) | "
            f"x={x_value:.3f} density={calor_reward:.3f} "
            f"reconstruction={reconstruction_reward:.3f} intrinsic={intrinsic_reward:.3f}"
        )

        observation_tiles = obs_array[:tile_feature_count]
        observation_rest = obs_array[tile_feature_count:]
        reconstruction_tiles = reconstruction_array[:tile_feature_count]
        reconstruction_rest = reconstruction_array[tile_feature_count:]
        err_cap = 1.0
        observation_image = _compose_observation_image(
            observation_tiles, observation_rest, grid_h, grid_w, tile_in, 0.0, 1.0, 0.0, 1.0
        )
        reconstruction_image = _compose_observation_image(
            reconstruction_tiles, reconstruction_rest, grid_h, grid_w, tile_in, 0.0, 1.0, 0.0, 1.0
        )
        error_image = _compose_observation_image(
            np.clip(error_array[:tile_feature_count], 0.0, err_cap),
            np.clip(error_array[tile_feature_count:], 0.0, err_cap),
            grid_h,
            grid_w,
            tile_in,
            0.0,
            err_cap,
            0.0,
            err_cap,
        )
        latent_image = _vector_to_square_image(latent_array)
        game_image = np.asarray(render_game(env_state)).clip(0, 255).astype(np.uint8)

        for index, panel in ((0, observation_image), (1, reconstruction_image), (2, error_image), (5, game_image)):
            if handles[index] is None:
                handles[index] = axes.flat[index].imshow(panel, interpolation="nearest")
            else:
                handles[index].set_data(panel)

        finite_latent = latent_image[np.isfinite(latent_image)]
        latent_min = float(finite_latent.min())
        latent_max = float(finite_latent.max())
        if handles[3] is None:
            handles[3] = axes.flat[3].imshow(latent_image, interpolation="nearest", cmap=scalar_cmap)
            figure.colorbar(handles[3], ax=axes.flat[3], fraction=0.046)
        else:
            handles[3].set_data(latent_image)
        handles[3].set_clim(latent_min, latent_max)

        reward_limit = max(float(np.max(np.abs(reward_pixels))), 1e-6)
        if handles[4] is None:
            handles[4] = axes.flat[4].imshow(
                reward_pixels,
                interpolation="nearest",
                cmap=reward_cmap,
                vmin=-reward_limit,
                vmax=reward_limit,
                aspect="equal",
            )
            figure.colorbar(handles[4], ax=axes.flat[4], fraction=0.046)
        else:
            handles[4].set_data(reward_pixels)
            handles[4].set_clim(-reward_limit, reward_limit)
        axes.flat[4].set_title(
            f"x={x_value:.3f} | density={calor_reward:.3f} | "
            f"reconstruction={reconstruction_reward:.3f} | total={intrinsic_reward:.3f}",
            fontsize=7,
            pad=2,
        )

        figure.canvas.draw_idle()
        try:
            plt.pause(0.001)
        except Exception:
            pass
        figure.savefig(os.path.join(image_save_dir, "viz_latest.png"), dpi=110)
        # Unscaled game render, for use as a figure panel.
        plt.imsave(os.path.join(image_save_dir, "game_latest.png"), game_image)

        command = input().strip().lower()
        if command in ("q", "quit", "exit"):
            break
        reward_skip = None
        if command.startswith("r"):
            try:
                reward_skip = _parse_reward_skip_command(command)
            except ValueError as error:
                print(error)
                continue
        skip_mode = command in ("a", "i", "d") or reward_skip is not None
        if command == "":
            chosen_action = int(output["action"][0])
        elif command.isdigit():
            chosen_action = int(command)
            if not 0 <= chosen_action < num_actions:
                print(f"Invalid action {chosen_action}; valid range " f"0-{num_actions - 1}")
                continue
        elif skip_mode:
            chosen_action = int(output["action"][0])
        else:
            print(f"Unknown command: {command!r}")
            continue

        skipped_steps = 0
        while True:
            rng, step_rng = jax.random.split(rng)
            old_achievements = env_state.achievements
            obs, env_state, _, done, _ = env.step(step_rng, env_state, chosen_action, env_params)
            new_achievements = env_state.achievements
            gained = [
                index
                for index in range(len(old_achievements))
                if old_achievements[index] == 0 and new_achievements[index] == 1
            ]
            step_index += 1
            skipped_steps += 1
            if not skip_mode:
                break
            stop = bool(done) and skipped_steps > 10000
            next_output = None
            if command == "a" and gained:
                stop = True
            elif command == "i" and bool(new_achievements[iron_index]):
                stop = True
            elif command == "d" and bool(new_achievements[diamond_index]):
                stop = True
            elif reward_skip is not None:
                output_key, reward_label, reward_threshold = reward_skip
                next_obs_batch = jnp.expand_dims(obs, axis=0)
                rng, action_rng = jax.random.split(rng)
                next_output = _agent_step(next_obs_batch, action_rng)
                reward_value = float(next_output[output_key][0])
                if reward_value >= reward_threshold:
                    print(
                        f"  -> {reward_label} reward {reward_value:.4f} >= "
                        f"{reward_threshold:.4f} after {skipped_steps} steps"
                    )
                    stop = True
            if stop:
                for index in gained:
                    print(
                        f"  -> achievement: {Achievement(index).name} "
                        f"({int(new_achievements.sum())}/{len(Achievement)})"
                    )
                if done:
                    print("  -- episode reset --")
                break
            if next_output is None:
                next_obs_batch = jnp.expand_dims(obs, axis=0)
                rng, action_rng = jax.random.split(rng)
                next_output = _agent_step(next_obs_batch, action_rng)
            chosen_action = int(next_output["action"][0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--total_timesteps", type=lambda x: int(float(x)), default=int(1e9))
    parser.add_argument("--num_envs", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--num_steps", type=int, default=64)
    parser.add_argument("--update_epochs", type=int, default=4)

    parser.add_argument("--env_name", type=str, default="Craftax-Classic-Symbolic-v1")
    parser.add_argument("--supervised", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--extrinsic_reward_scale",
        type=float,
        default=10.0,
        help="Scale task reward in supervised runs to balance intrinsic reward.",
    )

    parser.add_argument("--use_wandb", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--wandb_suffix", type=str, default="calor")

    parser.add_argument("--num_minibatches", type=int, default=8)
    parser.add_argument("--gamma", type=float, default=0.999)
    parser.add_argument("--gae_lambda", type=float, default=0.8)
    parser.add_argument("--clip_eps", type=float, default=0.2)
    parser.add_argument("--ent_coef", type=float, default=0.01)
    parser.add_argument("--vf_coef", type=float, default=0.5)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--activation", type=str, default="leaky_relu")
    parser.add_argument("--calor_latent_activation", type=str, default="")
    parser.add_argument("--calor_conv", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--debug", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--jit", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--profile_port", type=int, default=0, help="JAX profiler port; 0 disables profiling.")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--save_policy", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--play", action="store_true", help="Load saved policy and run interactively (requires --seed)")
    parser.add_argument("--visualize", action="store_true")

    # Classic
    parser.add_argument("--calor_tile_in", type=int, default=21)
    parser.add_argument("--calor_grid_h", type=int, default=7)
    parser.add_argument("--calor_grid_w", type=int, default=9)
    # Craftax
    # parser.add_argument("--calor_tile_in", type=int, default=83)
    # parser.add_argument("--calor_grid_h", type=int, default=9)
    # parser.add_argument("--calor_grid_w", type=int, default=11)

    parser.add_argument("--checkpoint_every_steps", type=lambda x: int(float(x)), default=int(1e8))
    parser.add_argument("--num_repeats", type=int, default=1)
    parser.add_argument("--layer_size", type=int, default=512)
    parser.add_argument("--wandb_project", type=str)
    parser.add_argument("--wandb_entity", type=str)
    parser.add_argument("--wandb_name", type=str, default="unknown")
    parser.add_argument("--use_optimistic_resets", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--optimistic_reset_ratio", type=int, default=16)

    parser.add_argument("--ewma_return_norm_weight", type=float, default=0.999)
    parser.add_argument("--train_calor", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--exploration_update_epochs", type=int, default=1)
    parser.add_argument("--calor_codec_update_epochs", type=int, default=2)
    parser.add_argument("--calor_error_weighted_reconstruction", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--calor_decorrelate_minibatches", action=argparse.BooleanOptionalAction, default=True)

    parser.add_argument("--calor_latent_size", type=int, default=512)
    parser.add_argument("--calor_codec_lr", type=float, default=1e-4)
    parser.add_argument("--calor_beta_1", type=float, default=0.99)
    parser.add_argument("--calor_layer_size", type=int, default=512)
    parser.add_argument("--calor_num_layers", type=int, default=5)

    parser.add_argument("--calor_predictor_lr", type=float, default=2e-4)
    parser.add_argument("--calor_predictor_latent_ewma_decay", type=float, default=0.999)
    parser.add_argument("--calor_pareto_shape", type=float, default=2.0)
    parser.add_argument("--calor_calibration_loss_weight", type=float, default=0.01)
    parser.add_argument("--calor_ordering_loss_weight", type=float, default=1.0)
    parser.add_argument("--calor_episode_length_ordering_loss_weight", type=float, default=10.0)
    parser.add_argument("--calor_density_reward_coeff", type=float, default=1.0)
    parser.add_argument("--calor_reconstruction_reward_coeff", type=float, default=1.0)
    parser.add_argument("--calor_reconstruction_reward_ewma_decay", type=float, default=0.999)
    parser.add_argument("--calor_reconstruction_reward_max", type=float, default=10.0)
    parser.add_argument("--calor_alive_reward_coeff", type=float, default=0.0)
    parser.add_argument("--calor_diamond_reward_coeff", type=float, default=0.0)
    parser.add_argument("--calor_iron_reward_coeff", type=float, default=0.0)

    # override the run-id method name (else derived from ablation flags)
    parser.add_argument("--method", type=str, default=None)
    # override the full run directory (else results/<method>_<seed>)
    parser.add_argument("--results_dir", type=str, default=None)

    args, rest_args = parser.parse_known_args(sys.argv[1:])

    if rest_args:
        raise ValueError(f"Unknown args {rest_args}")

    if args.play:
        if args.seed is None:
            print("--seed is required for --play mode")
            sys.exit(1)
        play_policy(args)
    elif args.visualize:
        play_calor(args)
    else:
        if args.seed is None:
            args.seed = np.random.randint(2**31)
        if args.jit:
            run_ppo(args)
        else:
            with jax.disable_jit():
                run_ppo(args)
