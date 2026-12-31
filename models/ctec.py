"""Temporal contrastive representation and recurrent PPO models for C-TeC.

Ported from the C-TeC authors' public release (github.com/FaisalAhmed0/c-tec,
``craftax`` branch, commit e7d64b4).
"""

import functools

import distrax
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from flax.linen.initializers import constant, orthogonal

class ScannedGRU(nn.Module):
    @functools.partial(
        nn.scan,
        variable_broadcast="params",
        in_axes=0,
        out_axes=0,
        split_rngs={"params": False},
    )
    @nn.compact
    def __call__(self, carry, inputs):
        x, reset = inputs
        carry = jnp.where(reset[:, None], jnp.zeros_like(carry), carry)
        return nn.GRUCell(features=carry.shape[-1])(carry, x)


class CTECActorCriticRNN(nn.Module):
    action_dim: int
    hidden_size: int = 512

    @nn.compact
    def __call__(self, hidden, inputs):
        obs, reset = inputs
        embedding = nn.relu(
            nn.Dense(
                self.hidden_size,
                kernel_init=orthogonal(np.sqrt(2)),
                bias_init=constant(0.0),
            )(obs)
        )
        hidden, embedding = ScannedGRU()(hidden, (embedding, reset))

        actor = nn.relu(
            nn.Dense(self.hidden_size, kernel_init=orthogonal(2))(embedding)
        )
        actor = nn.relu(nn.Dense(self.hidden_size, kernel_init=orthogonal(2))(actor))
        logits = nn.Dense(
            self.action_dim,
            kernel_init=orthogonal(0.01),
            bias_init=constant(0.0),
        )(actor)
        critic = nn.relu(
            nn.Dense(self.hidden_size, kernel_init=orthogonal(2))(embedding)
        )
        critic = nn.relu(nn.Dense(self.hidden_size, kernel_init=orthogonal(2))(critic))
        value = nn.Dense(
            1, kernel_init=orthogonal(1.0), bias_init=constant(0.0)
        )(critic)
        return hidden, distrax.Categorical(logits=logits), value[..., 0]


class CTECContrastiveModel(nn.Module):
    """Separate state-action and future-state encoders from C-TeC."""

    action_dim: int
    representation_dim: int = 64
    hidden_size: int = 1024
    num_layers: int = 3
    normalize_representations: bool = True

    def _mlp(self, x):
        for _ in range(self.num_layers):
            x = nn.relu(
                nn.Dense(
                    self.hidden_size,
                    kernel_init=jax.nn.initializers.lecun_uniform(),
                )(x)
            )
        return nn.Dense(
            self.representation_dim,
            kernel_init=jax.nn.initializers.lecun_uniform(),
        )(x)

    @nn.compact
    def __call__(self, obs, action, future_obs):
        sa = obs
        future = future_obs
        action_onehot = jax.nn.one_hot(action, self.action_dim)
        sa = jnp.concatenate((sa, action_onehot), axis=-1)
        sa = self._mlp(sa)
        future = self._mlp(future)
        if self.normalize_representations:
            sa = sa / (jnp.linalg.norm(sa, axis=-1, keepdims=True) + 1e-8)
            future = future / (
                jnp.linalg.norm(future, axis=-1, keepdims=True) + 1e-8
            )
            log_temperature = self.param(
                "temperature", lambda key: jnp.zeros((), dtype=jnp.float32)
            )
            sa = sa / jnp.exp(log_temperature)
        return sa, future


def negative_l2_similarity(sa_rep, future_rep):
    """All-pairs C-TeC similarity used by the InfoNCE objective."""
    return -jnp.sqrt(
        jnp.maximum(
            jnp.square(sa_rep[:, None, :] - future_rep[None, :, :]).sum(-1),
            1e-12,
        )
    )


def ctec_infonce_loss(sa_rep, future_rep):
    similarity = negative_l2_similarity(sa_rep, future_rep)
    positives = jnp.diag(similarity)
    return (-positives + jax.nn.logsumexp(similarity, axis=-1)).mean()


def ctec_intrinsic_reward(sa_rep, future_rep):
    """C-TeC reward is negative matched-pair similarity, i.e. L2 distance."""
    return jnp.sqrt(
        jnp.maximum(jnp.square(sa_rep - future_rep).sum(-1), 1e-12)
    )
