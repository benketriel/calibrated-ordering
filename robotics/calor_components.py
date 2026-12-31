"""CALOR components for the C-TeC release's off-policy SAC scaffold.

This is the vector-observation counterpart of ``models/calor.py``.  The model
keeps CALOR's reconstruction, rarity-ordering, and Pareto-calibration objectives, while
the generated ``calor.py`` supplies the exact replay buffer, SAC learner,
environment, and evaluation code used by the released robotics baselines.
That scaffold is the C-TeC authors' public release
(github.com/FaisalAhmed0/c-tec), fetched by ``setup_robotics.py``.
"""

from __future__ import annotations

from dataclasses import dataclass

import flax.linen as nn
import jax
import jax.numpy as jnp
from jax import lax

from args import RND_args

EPSILON = 1e-8


def rms_mean_std(state):
    """Return the mean and population standard deviation from Welford state."""
    count, mean, m2 = state
    std = jnp.sqrt(jnp.maximum(m2 / jnp.maximum(count, 1.0), 0.0))
    return mean, std


def update_rms_batch(state, values):
    """Merge a batch into Welford state without a sequential sample scan."""
    count, mean, m2 = state
    batch_count = jnp.asarray(values.shape[0], dtype=jnp.result_type(count, values))
    batch_mean = jnp.mean(values, axis=0)
    batch_m2 = jnp.sum(jnp.square(values - batch_mean), axis=0)

    total_count = count + batch_count
    delta = batch_mean - mean
    new_mean = mean + delta * batch_count / total_count
    new_m2 = m2 + batch_m2 + jnp.square(delta) * count * batch_count / total_count
    return total_count, new_mean, new_m2


@dataclass
class CALOR_args(RND_args):
    exp_name: str = "calor"
    model: str = "calor"
    calor_codec_lr: float = 1e-4
    calor_predictor_lr: float = 2e-4
    calor_beta_1: float = 0.99
    calor_latent_size: int = 32
    calor_layer_size: int = 256
    calor_num_layers: int = 4
    calor_pareto_shape: float = 2.0
    calor_calibration_loss_weight: float = 0.01
    calor_ordering_loss_weight: float = 1.0
    calor_episode_length_ordering_loss_weight: float = 0.0
    calor_density_reward_coeff: float = 1.0
    calor_reconstruction_reward_coeff: float = 1.0
    calor_reconstruction_reward_max: float = 10.0
    calor_error_weighted_reconstruction: bool = True


class MLP(nn.Module):
    width: int
    depth: int
    output_size: int

    @nn.compact
    def __call__(self, x):
        for _ in range(self.depth):
            x = nn.relu(nn.Dense(self.width)(x))
        return nn.Dense(self.output_size)(x)


class CALOR(nn.Module):
    args: object

    def setup(self):
        args = self.args
        self.encoder = MLP(args.calor_layer_size, args.calor_num_layers, args.calor_latent_size)
        self.decoder = MLP(args.calor_layer_size, args.calor_num_layers, args.calor_observation_dim)
        self.predictor = MLP(args.calor_layer_size, args.calor_num_layers, 1)

    def encode(self, observations):
        return self.encoder(observations)

    def __call__(self, observations, mean, std):
        safe_std = jnp.where(std > 1e-6, std, 1.0)
        observations = (observations - mean) / safe_std
        latent = self.encoder(observations)
        reconstruction = self.decoder(latent)
        normalized_latent = (latent - jnp.mean(latent, axis=0, keepdims=True)) / (
            jnp.std(latent, axis=0, keepdims=True) + 1e-6
        )
        prediction = self.predictor(lax.stop_gradient(normalized_latent)).squeeze(-1)
        return observations, latent, reconstruction, prediction


def _nearest_neighbor_distance(latent):
    squared_norm = jnp.sum(jnp.square(latent), axis=-1)
    distances = squared_norm[:, None] + squared_norm[None, :] - 2.0 * latent @ latent.T
    distances = jnp.maximum(distances, 0.0)
    distances = jnp.where(jnp.eye(latent.shape[0], dtype=bool), jnp.inf, distances)
    return jnp.sqrt(jnp.min(distances, axis=1))


def _ordering_loss(ordered_predictions):
    count = ordered_predictions.shape[0]
    valid = jnp.arange(count)[:, None] < jnp.arange(count)[None, :]
    losses = jax.nn.softplus(ordered_predictions[:, None] - ordered_predictions[None, :])
    return jnp.sum(jnp.where(valid, losses, 0.0)) / jnp.maximum(count * (count - 1) // 2, 1)


def make_calor_loss(calor_network, args):
    def calor_loss(calor_params, normalizer_params, transitions, goal_indices, mean, std):
        del normalizer_params
        observations = transitions.observation[:, goal_indices]
        target, latent, reconstruction, prediction = calor_network.apply(calor_params, observations, mean, std)

        squared_error = jnp.square(target - reconstruction)
        reconstruction_mse = jnp.mean(squared_error)
        if args.calor_error_weighted_reconstruction:
            weights = lax.stop_gradient(squared_error + EPSILON)
            weights = weights / jnp.maximum(jnp.mean(weights), EPSILON)
            reconstruction_objective = jnp.mean(squared_error * weights)
        else:
            reconstruction_objective = reconstruction_mse

        ordering_loss = jnp.asarray(0.0, dtype=prediction.dtype)
        nearest = jnp.zeros_like(prediction)
        if args.calor_ordering_loss_weight != 0.0:
            normalized_latent = (latent - jnp.mean(latent, axis=0, keepdims=True)) / (
                jnp.std(latent, axis=0, keepdims=True) + 1e-6
            )
            nearest = _nearest_neighbor_distance(lax.stop_gradient(normalized_latent))
            density_order = jnp.argsort(nearest)
            ordering_loss = _ordering_loss(prediction[density_order])

        count = prediction.shape[0]
        # Fixed midpoint plotting positions for the sorted batch; these are
        # empirical rarity percentiles, not outputs of the predictor.
        quantiles = (jnp.arange(count, dtype=prediction.dtype) + 0.5) / count
        target_log_quantiles = -jnp.log1p(-quantiles) / args.calor_pareto_shape
        predicted_log_rewards = jnp.log1p(jnp.sort(jax.nn.softplus(prediction)))
        calibration_loss = jnp.mean(jnp.square(predicted_log_rewards - target_log_quantiles))

        episode_ordering_loss = jnp.asarray(0.0, dtype=prediction.dtype)
        if args.calor_episode_length_ordering_loss_weight != 0.0:
            episode_age = transitions.extras["state_extras"]["steps"]
            episode_order = jnp.argsort(lax.stop_gradient(episode_age))
            episode_ordering_loss = _ordering_loss(prediction[episode_order])

        predictor_loss = (
            args.calor_calibration_loss_weight * calibration_loss
            + args.calor_ordering_loss_weight * ordering_loss
            + args.calor_episode_length_ordering_loss_weight * episode_ordering_loss
        )
        total_loss = (
            reconstruction_objective
            + predictor_loss
        )
        diagnostics = {
            "calor_reconstruction_loss": reconstruction_mse,
            "calor_reconstruction_objective": reconstruction_objective,
            "calor_predictor_loss": predictor_loss,
            "calor_calibration_loss": calibration_loss,
            "calor_ordering_loss": ordering_loss,
            "calor_episode_length_ordering_loss": episode_ordering_loss,
            "calor_prediction_mean": jnp.mean(jax.nn.softplus(prediction)),
            "calor_prediction_max": jnp.max(jax.nn.softplus(prediction)),
            "calor_nearest_distance_mean": jnp.mean(nearest),
            "calor_latent_mean": jnp.mean(latent),
            "calor_latent_std": jnp.std(latent),
        }
        return total_loss, diagnostics

    return calor_loss


def calor_reward(
    calor_network,
    calor_params,
    transitions,
    goal_indices,
    reconstruction_rms_state,
    observation_rms_state,
    _rwd_rms,
    args,
):
    """Compute CALOR reward and update its reconstruction-error RMS state."""
    observations = transitions.next_observation[:, :, goal_indices]
    flat = observations.reshape(-1, observations.shape[-1])
    observation_mean, observation_std = rms_mean_std(observation_rms_state)
    target, _latent, reconstruction, prediction = calor_network.apply(
        calor_params, flat, observation_mean, observation_std
    )
    density_reward = jnp.log1p(jax.nn.softplus(prediction)) * args.calor_pareto_shape * args.calor_density_reward_coeff
    reconstruction_error = jnp.mean(jnp.square(target - reconstruction), axis=-1)
    reconstruction_rms_state = update_rms_batch(
        reconstruction_rms_state, jnp.square(reconstruction_error)
    )
    mean_squared_error, _std = rms_mean_std(reconstruction_rms_state)
    reconstruction_reward = (
        reconstruction_error
        / jnp.sqrt(jnp.maximum(mean_squared_error, EPSILON))
        * args.calor_reconstruction_reward_coeff
    )
    reconstruction_reward = jnp.minimum(reconstruction_reward, args.calor_reconstruction_reward_max)
    reward = density_reward + reconstruction_reward
    reward_diagnostics = {
        "calor_density_reward_mean": jnp.mean(density_reward),
        "calor_density_reward_max": jnp.max(density_reward),
        "calor_reconstruction_reward_mean": jnp.mean(reconstruction_reward),
        "calor_reconstruction_reward_max": jnp.max(reconstruction_reward),
    }
    return (
        lax.stop_gradient(reward.reshape(observations.shape[:2])),
        reconstruction_rms_state,
        reward_diagnostics,
    )
