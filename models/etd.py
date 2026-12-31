"""Temporal-distance model for ETD (Episodic Novelty Through Temporal Distance).

Ported from the authors' public release (github.com/Jackory/ETD, file
``src/algo/intrinsic_rewards/tdd.py``, Apache-2.0, see THIRD_PARTY_NOTICES.md)
with its defaults: an MRN quasimetric
with a potential term, the symmetric InfoNCE objective, and an episodic reward
equal to the minimum temporal distance to earlier states of the same episode.
The released model uses a CNN trunk for pixels; Craftax-Classic observations
are symbolic vectors, so the trunk here is a single LayerNorm MLP layer.
"""

import flax.linen as nn
import jax
import jax.numpy as jnp


def mrn_distance(x, y):
    """Metric Residual Network quasimetric d(x -> y) (Liu et al., 2023)."""
    half = x.shape[-1] // 2
    max_component = jnp.max(jax.nn.relu(x[..., :half] - y[..., :half]), axis=-1)
    l2_component = jnp.sqrt(
        jnp.square(x[..., half:] - y[..., half:]).sum(-1) + 1e-8
    )
    return max_component + l2_component


class _OutputHead(nn.Module):
    latents_dim: int
    output_dim: int
    num_layers: int

    @nn.compact
    def __call__(self, x):
        for _ in range(self.num_layers):
            x = nn.relu(nn.LayerNorm()(nn.Dense(self.latents_dim)(x)))
        return nn.Dense(self.output_dim)(x)


class ETDModel(nn.Module):
    """Shared trunk with a quasimetric embedding head and a potential head."""

    features_dim: int = 256
    latents_dim: int = 256
    representation_dim: int = 64
    mlp_layers: int = 1

    def setup(self):
        self.trunk = nn.Dense(self.features_dim)
        self.trunk_norm = nn.LayerNorm()
        self.encoder = _OutputHead(
            self.latents_dim, self.representation_dim, self.mlp_layers
        )
        self.potential = _OutputHead(self.latents_dim, 1, self.mlp_layers)

    def _features(self, obs):
        return nn.relu(self.trunk_norm(self.trunk(obs)))

    def embed(self, obs):
        return self.encoder(self._features(obs))

    def __call__(self, obs, future_obs):
        future_features = self._features(future_obs)
        phi_x = self.encoder(self._features(obs))
        phi_y = self.encoder(future_features)
        potential_y = self.potential(future_features)[..., 0]
        return phi_x, phi_y, potential_y


def etd_contrastive_loss(
    phi_x, phi_y, potential_y, loss_fn="infonce_symmetric", logsumexp_coef=0.0
):
    """InfoNCE over the ``mrn_pot`` energy, matching the released objective."""
    logits = potential_y[None, :] - mrn_distance(phi_x[:, None, :], phi_y[None, :, :])
    forward = -jnp.diag(jax.nn.log_softmax(logits, axis=1)).mean()
    backward = -jnp.diag(jax.nn.log_softmax(logits, axis=0)).mean()
    if loss_fn == "infonce":
        loss = forward
    elif loss_fn == "infonce_backward":
        loss = backward
    elif loss_fn == "infonce_symmetric":
        loss = 0.5 * (forward + backward)
    else:
        raise ValueError(f"Unknown ETD loss {loss_fn}")
    logsumexp_penalty = jnp.mean(
        jnp.square(jax.nn.logsumexp(logits + 1e-6, axis=1))
    )
    accuracy = jnp.mean(jnp.argmax(logits, axis=1) == jnp.arange(logits.shape[0]))
    return loss + logsumexp_coef * logsumexp_penalty, (loss, accuracy)


def episodic_min_distance(memory, count, phi, chunk_size):
    """Minimum of d(memory_i -> phi) over each environment's valid memory rows.

    ``memory`` is time-major ``[memory_size, num_envs, dim]`` and ``count`` holds
    the number of valid rows per environment. Only chunks up to the longest
    active episode are read, so the cost tracks episode length rather than the
    allocated memory size.
    """
    num_active_chunks = (jnp.max(count) + chunk_size - 1) // chunk_size
    offsets = jnp.arange(chunk_size)[:, None]

    def body(chunk_index, best):
        start = chunk_index * chunk_size
        chunk = jax.lax.dynamic_slice_in_dim(memory, start, chunk_size, axis=0)
        distance = mrn_distance(chunk, phi[None, :, :])
        valid = (start + offsets) < count[None, :]
        distance = jnp.where(valid, distance, jnp.inf)
        return jnp.minimum(best, distance.min(axis=0))

    initial = jnp.full(count.shape, jnp.inf, dtype=phi.dtype)
    return jax.lax.fori_loop(0, num_active_chunks, body, initial)


def insert_episodic_memory(memory, length, phi, reset):
    """Append ``phi`` to each environment's episode memory (ring buffer).

    Where ``reset`` is set the memory is restarted with ``phi`` as its only row,
    which mirrors the release clearing its history when an episode ends and then
    seeding it with the first observation of the next episode.
    """
    length = jnp.where(reset, 0, length)
    position = length % memory.shape[0]
    memory = memory.at[position, jnp.arange(memory.shape[1])].set(phi)
    return memory, length + 1
