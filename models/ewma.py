import jax
import jax.numpy as jnp
from typing import NamedTuple


class EwmaState(NamedTuple):
    mean: jnp.ndarray
    var: jnp.ndarray
    debias: jnp.ndarray


def ewma_init(shape=()):
    return EwmaState(jnp.zeros(shape, jnp.float32), jnp.zeros(shape, jnp.float32), jnp.array(0.0, jnp.float32))


def ewma_update(state: EwmaState, x: jnp.ndarray, weight: float = 0.9, axis=None) -> EwmaState:
    """Update debiased EWMA mean and central variance from an arbitrary batch."""
    batch_mean = jnp.mean(x, axis=axis)
    batch_var = jnp.var(x, axis=axis)
    debias = state.debias * weight + (1.0 - weight)
    old_mix = weight * state.debias / jnp.maximum(debias, jnp.finfo(jnp.float32).tiny)
    batch_mix = (1.0 - weight) / jnp.maximum(debias, jnp.finfo(jnp.float32).tiny)
    delta = batch_mean - state.mean
    mean = old_mix * state.mean + batch_mix * batch_mean
    var = old_mix * state.var + batch_mix * batch_var + old_mix * batch_mix * jnp.square(delta)
    return EwmaState(mean, jnp.maximum(var, 0.0), debias)


def _ewma_mean_var(state: EwmaState, eps: float = 1e-8):
    return state.mean, jnp.maximum(eps, state.var)


def ewma_normalize(state: EwmaState, x: jnp.ndarray, also_mean: bool = True, eps: float = 1e-8):
    # handle cold start (no debias yet)
    def _do(x):
        mean, var = _ewma_mean_var(state, eps)
        if also_mean:
            x = x - mean
        return x / jnp.sqrt(var)

    return jax.lax.cond(state.debias <= 0.0, lambda _: x, lambda _: _do(x), operand=None)


def ewma_denormalize(state: EwmaState, x: jnp.ndarray, eps: float = 1e-8):
    def _do(x):
        mean, var = _ewma_mean_var(state, eps)
        return x * jnp.sqrt(var) + mean

    return jax.lax.cond(state.debias <= 0.0, lambda _: x, lambda _: _do(x), operand=None)
