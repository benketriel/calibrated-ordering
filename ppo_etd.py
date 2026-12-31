"""PPO implementation of ETD for Craftax.

ETD (Episodic Novelty Through Temporal Distance, Jiang et al., ICLR 2025) is
ported from the authors' public release (github.com/Jackory/ETD, Apache-2.0,
built on the DEIR codebase by Shanchuan Wan). The PPO
learner, recurrent policy, and environment/logging glue are shared with the
C-TeC port in ``ppo_ctec.py`` so every comparison uses the same protocol.
That learner is adapted from Craftax Baselines, which in turn adapts PureJaxRL
by Chris Lu (github.com/luchris429/purejaxrl).

Deviations from the release, all forced by the setting or by JAX:
  * Symbolic observations use an MLP trunk instead of the release's CNN.
  * Episodic memory stores quasimetric embeddings at insertion time; the
    release stores trunk features and re-applies the head every step.
  * The memory is a fixed-size per-environment ring buffer
    (``--etd_memory_size``, default the Craftax-Classic episode cap).
  * The temporal-distance model is updated after the policy update rather
    than interleaved with it, using the same number of epochs and batch size.
"""

import argparse
import json
import os
import sys
import time
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
import wandb
from flax.training.train_state import TrainState

from benchmark_env import make_benchmark_env
from logz.batch_logging import (
    batch_log,
    close_local_log,
    create_log_dict,
    init_local_log,
    local_log,
)
from models.ctec import CTECActorCriticRNN
from models.etd import (
    ETDModel,
    episodic_min_distance,
    etd_contrastive_loss,
    insert_episodic_memory,
)

_REWARD_NORMS = ("standardize", "scale", "none")


class Transition(NamedTuple):
    reset: jax.Array
    done: jax.Array
    action: jax.Array
    value: jax.Array
    reward_e: jax.Array
    reward_i: jax.Array
    reward: jax.Array
    log_prob: jax.Array
    obs: jax.Array
    info: dict


def _sample_future_in_episode(rng, obs, done, discount):
    """Sample obs[t + k], k >= 1, with P(k) proportional to discount ** (k - 1).

    Futures never cross an episode end or the rollout boundary. When no later
    state exists the current state is returned, as in the release.
    """
    num_steps = obs.shape[0]
    indices = jnp.arange(num_steps, dtype=jnp.int32)

    def find_end(next_end, item):
        index, terminal = item
        end = jnp.where(terminal, index, next_end)
        return end, end

    initial_end = jnp.full(done.shape[1:], num_steps - 1, dtype=jnp.int32)
    _, episode_end = jax.lax.scan(
        find_end, initial_end, (indices, done), reverse=True
    )

    source = indices[:, None, None]
    target = indices[None, None, :]
    valid = (target > source) & (target <= episode_end[:, :, None])
    has_future = valid.any(axis=-1, keepdims=True)
    offset = (target - source - 1).astype(jnp.float32)
    logits = jnp.where(valid, offset * jnp.log(discount), -jnp.inf)
    logits = jnp.where(
        has_future, logits, jnp.where(target == source, 0.0, -jnp.inf)
    )
    sampled_index = jax.random.categorical(rng, logits, axis=-1)

    def gather_environment(env_obs, env_indices):
        return env_obs[env_indices]

    return jax.vmap(gather_environment, in_axes=(1, 1), out_axes=1)(
        obs, sampled_index
    )


def make_train(config):
    config["NUM_UPDATES"] = (
        config["TOTAL_TIMESTEPS"] // config["NUM_STEPS"] // config["NUM_ENVS"]
    )
    if config["NUM_ENVS"] % config["NUM_MINIBATCHES"] != 0:
        raise ValueError("ETD recurrent minibatches require NUM_ENVS divisible by NUM_MINIBATCHES")
    if config["ETD_REWARD_NORM"] not in _REWARD_NORMS:
        raise ValueError(f"--etd_reward_norm must be one of {_REWARD_NORMS}")
    rollout_size = config["NUM_STEPS"] * config["NUM_ENVS"]
    etd_num_batches = rollout_size // config["ETD_BATCH_SIZE"]
    if etd_num_batches < 1:
        raise ValueError("--etd_batch_size exceeds the rollout size")
    chunk_size = config["ETD_MEMORY_CHUNK"]
    memory_size = -(-config["ETD_MEMORY_SIZE"] // chunk_size) * chunk_size

    env, env_params = make_benchmark_env(config)
    obs_shape = env.observation_space(env_params).shape
    num_actions = env.action_space(env_params).n

    def linear_schedule(count):
        updates_per_iteration = config["NUM_MINIBATCHES"] * config["UPDATE_EPOCHS"]
        frac = 1.0 - (count // updates_per_iteration) / config["NUM_UPDATES"]
        return config["LR"] * frac

    def train(rng):
        policy = CTECActorCriticRNN(
            action_dim=num_actions,
            hidden_size=config["LAYER_SIZE"],
        )
        hidden = jnp.zeros((config["NUM_ENVS"], config["LAYER_SIZE"]))
        init_obs = jnp.zeros(
            (1, config["NUM_ENVS"], *obs_shape),
            dtype=jnp.float32,
        )
        init_reset = jnp.zeros((1, config["NUM_ENVS"]), dtype=bool)
        rng, key = jax.random.split(rng)
        policy_params = policy.init(key, hidden, (init_obs, init_reset))
        policy_lr = linear_schedule if config["ANNEAL_LR"] else config["LR"]
        policy_tx = optax.chain(
            optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
            optax.adam(policy_lr, eps=1e-5),
        )
        policy_state = TrainState.create(
            apply_fn=policy.apply, params=policy_params, tx=policy_tx
        )

        etd = ETDModel(
            features_dim=config["ETD_FEATURES_DIM"],
            latents_dim=config["ETD_LATENTS_DIM"],
            representation_dim=config["ETD_REPRESENTATION_DIM"],
            mlp_layers=config["ETD_MLP_LAYERS"],
        )
        etd_obs = jnp.zeros((1, *obs_shape), dtype=jnp.float32)
        rng, key = jax.random.split(rng)
        etd_params = etd.init(key, etd_obs, etd_obs)
        etd_tx = optax.chain(
            optax.clip_by_global_norm(config["ETD_MAX_GRAD_NORM"]),
            optax.adam(config["ETD_LR"], eps=1e-5),
        )
        etd_state = TrainState.create(
            apply_fn=etd.apply, params=etd_params, tx=etd_tx
        )

        def embed(params, obs):
            return etd.apply(params, obs, method=ETDModel.embed)

        rng, key = jax.random.split(rng)
        obs, env_state = env.reset(key, env_params)
        last_done = jnp.zeros((config["NUM_ENVS"],), dtype=bool)

        memory = jnp.zeros(
            (memory_size, config["NUM_ENVS"], config["ETD_REPRESENTATION_DIM"]),
            dtype=jnp.float32,
        )
        memory_length = jnp.zeros((config["NUM_ENVS"],), dtype=jnp.int32)
        memory, memory_length = insert_episodic_memory(
            memory,
            memory_length,
            embed(etd_state.params, obs),
            jnp.ones((config["NUM_ENVS"],), dtype=bool),
        )
        reward_stats = (jnp.zeros((), jnp.float32), jnp.ones((), jnp.float32))

        def update_step(runner_state, unused):
            (
                policy_state,
                etd_state,
                env_state,
                obs,
                last_done,
                hidden,
                memory,
                memory_length,
                reward_stats,
                rng,
                update_index,
            ) = runner_state
            rollout_hidden = hidden

            def env_step(step_state, unused):
                (
                    policy_state,
                    env_state,
                    obs,
                    last_done,
                    hidden,
                    memory,
                    memory_length,
                    rng,
                ) = step_state
                rng, action_key, env_key = jax.random.split(rng, 3)
                hidden, pi, value = policy.apply(
                    policy_state.params,
                    hidden,
                    (obs[None, ...], last_done[None, ...]),
                )
                action = pi.sample(seed=action_key)[0]
                log_prob = pi.log_prob(action[None, ...])[0]
                value = value[0]
                next_obs, env_state, reward_e, done, info = env.step(
                    env_key, env_state, action, env_params
                )
                if not config["SUPERVISED"]:
                    reward_e = jnp.zeros_like(reward_e)
                else:
                    reward_e = reward_e * config["EXTRINSIC_REWARD_SCALE"]

                # As in the release, the transition is scored against the
                # current episode memory before the memory is cleared on done.
                phi_next = embed(etd_state.params, next_obs)
                intrinsic = episodic_min_distance(
                    memory,
                    jnp.minimum(memory_length, memory_size),
                    phi_next,
                    chunk_size,
                )
                memory, memory_length = insert_episodic_memory(
                    memory, memory_length, phi_next, done
                )
                transition = Transition(
                    reset=last_done,
                    done=done,
                    action=action,
                    value=value,
                    reward_e=reward_e,
                    reward_i=intrinsic,
                    reward=reward_e,
                    log_prob=log_prob,
                    obs=obs,
                    info=info,
                )
                return (
                    policy_state,
                    env_state,
                    next_obs,
                    done,
                    hidden,
                    memory,
                    memory_length,
                    rng,
                ), transition

            step_state = (
                policy_state,
                env_state,
                obs,
                last_done,
                hidden,
                memory,
                memory_length,
                rng,
            )
            step_state, trajectory = jax.lax.scan(
                env_step, step_state, None, config["NUM_STEPS"]
            )
            (
                policy_state,
                env_state,
                obs,
                last_done,
                hidden,
                memory,
                memory_length,
                rng,
            ) = step_state

            # Per-rollout EMA standardization of the release's RunningMeanStd.
            raw_intrinsic = jax.lax.stop_gradient(trajectory.reward_i)
            momentum = config["ETD_REWARD_NORM_MOMENTUM"]
            reward_mean, reward_var = reward_stats
            reward_mean = momentum * reward_mean + (1.0 - momentum) * raw_intrinsic.mean()
            reward_var = momentum * reward_var + (1.0 - momentum) * jnp.mean(
                jnp.square(raw_intrinsic - reward_mean)
            )
            reward_stats = (reward_mean, reward_var)
            reward_std = jnp.sqrt(reward_var) + config["ETD_REWARD_NORM_EPS"]
            if config["ETD_REWARD_NORM"] == "standardize":
                intrinsic = (raw_intrinsic - reward_mean) / reward_std
            elif config["ETD_REWARD_NORM"] == "scale":
                intrinsic = raw_intrinsic / reward_std
            else:
                intrinsic = raw_intrinsic
            intrinsic = config["ETD_REWARD_COEFF"] * intrinsic
            reward = trajectory.reward_e + intrinsic
            trajectory = trajectory._replace(reward_i=intrinsic, reward=reward)

            _, _, last_value = policy.apply(
                policy_state.params,
                hidden,
                (obs[None, ...], last_done[None, ...]),
            )
            last_value = last_value[0]

            def gae_step(carry, transition):
                gae, next_value = carry
                delta = (
                    transition.reward
                    + config["GAMMA"] * next_value * (1 - transition.done)
                    - transition.value
                )
                gae = delta + (
                    config["GAMMA"]
                    * config["GAE_LAMBDA"]
                    * (1 - transition.done)
                    * gae
                )
                return (gae, transition.value), gae

            _, advantages = jax.lax.scan(
                gae_step,
                (jnp.zeros_like(last_value), last_value),
                trajectory,
                reverse=True,
                unroll=16,
            )
            targets = advantages + trajectory.value

            def update_epoch(epoch_state, unused):
                policy_state, rng = epoch_state
                rng, permutation_key = jax.random.split(rng)
                permutation = jax.random.permutation(
                    permutation_key, config["NUM_ENVS"]
                )
                envs_per_minibatch = config["NUM_ENVS"] // config["NUM_MINIBATCHES"]
                minibatch_indices = permutation.reshape(
                    config["NUM_MINIBATCHES"], envs_per_minibatch
                )

                def update_minibatch(policy_state, env_indices):
                    batch = jax.tree.map(
                        lambda x: jnp.take(x, env_indices, axis=1), trajectory
                    )
                    batch_adv = jnp.take(advantages, env_indices, axis=1)
                    batch_targets = jnp.take(targets, env_indices, axis=1)
                    batch_hidden = jnp.take(rollout_hidden, env_indices, axis=0)

                    def policy_loss(params):
                        _, pi, value = policy.apply(
                            params,
                            batch_hidden,
                            (batch.obs, batch.reset),
                        )
                        log_prob = pi.log_prob(batch.action)
                        value_clipped = batch.value + jnp.clip(
                            value - batch.value,
                            -config["CLIP_EPS"],
                            config["CLIP_EPS"],
                        )
                        value_loss = 0.5 * jnp.maximum(
                            jnp.square(value - batch_targets),
                            jnp.square(value_clipped - batch_targets),
                        ).mean()
                        normalized_adv = (batch_adv - batch_adv.mean()) / (
                            batch_adv.std() + 1e-8
                        )
                        ratio = jnp.exp(log_prob - batch.log_prob)
                        actor_loss = -jnp.minimum(
                            ratio * normalized_adv,
                            jnp.clip(
                                ratio,
                                1.0 - config["CLIP_EPS"],
                                1.0 + config["CLIP_EPS"],
                            )
                            * normalized_adv,
                        ).mean()
                        entropy = pi.entropy().mean()
                        total = (
                            actor_loss
                            + config["VF_COEF"] * value_loss
                            - config["ENT_COEF"] * entropy
                        )
                        return total, (value_loss, actor_loss, entropy)

                    (policy_total, policy_aux), policy_grad = jax.value_and_grad(
                        policy_loss, has_aux=True
                    )(policy_state.params)
                    policy_state = policy_state.apply_gradients(grads=policy_grad)
                    return policy_state, (policy_total, *policy_aux)

                policy_state, losses = jax.lax.scan(
                    update_minibatch, policy_state, minibatch_indices
                )
                return (policy_state, rng), losses

            (policy_state, rng), _ = jax.lax.scan(
                update_epoch,
                (policy_state, rng),
                None,
                config["UPDATE_EPOCHS"],
            )

            rng, future_key = jax.random.split(rng)
            future_obs = _sample_future_in_episode(
                future_key,
                trajectory.obs,
                trajectory.done,
                config["ETD_FUTURE_DISCOUNT"],
            )
            flat_obs = trajectory.obs.reshape((-1,) + obs_shape)
            flat_future = future_obs.reshape((-1,) + obs_shape)

            def etd_epoch(epoch_state, unused):
                etd_state, rng = epoch_state
                rng, permutation_key = jax.random.split(rng)
                permutation = jax.random.permutation(permutation_key, rollout_size)
                batch_indices = permutation[
                    : etd_num_batches * config["ETD_BATCH_SIZE"]
                ].reshape(etd_num_batches, config["ETD_BATCH_SIZE"])

                def etd_minibatch(etd_state, indices):
                    def loss_fn(params):
                        phi_x, phi_y, potential_y = etd.apply(
                            params, flat_obs[indices], flat_future[indices]
                        )
                        return etd_contrastive_loss(
                            phi_x,
                            phi_y,
                            potential_y,
                            config["ETD_LOSS_FN"],
                            config["ETD_LOGSUMEXP_COEF"],
                        )

                    (_, (loss, accuracy)), grad = jax.value_and_grad(
                        loss_fn, has_aux=True
                    )(etd_state.params)
                    etd_state = etd_state.apply_gradients(grads=grad)
                    return etd_state, (loss, accuracy)

                etd_state, etd_losses = jax.lax.scan(
                    etd_minibatch, etd_state, batch_indices
                )
                return (etd_state, rng), etd_losses

            (etd_state, rng), (etd_loss, etd_accuracy) = jax.lax.scan(
                etd_epoch,
                (etd_state, rng),
                None,
                config["ETD_UPDATE_EPOCHS"],
            )

            completed = trajectory.info["returned_episode"]
            denominator = jnp.maximum(completed.sum(), 1)
            metric = jax.tree.map(
                lambda x: (x * completed).sum() / denominator, trajectory.info
            )
            metric["reward_i"] = intrinsic.mean()
            metric["reward_e"] = trajectory.reward_e.mean()
            metric["etd_raw_reward"] = raw_intrinsic.mean()
            metric["etd_loss"] = etd_loss.mean()
            metric["etd_accuracy"] = etd_accuracy.mean()

            if config["DEBUG"]:
                def callback(metric, update_index):
                    to_log = create_log_dict(metric, config)
                    to_log["intrinsic_reward"] = metric["reward_i"]
                    to_log["extrinsic_reward"] = metric["reward_e"]
                    to_log["etd_raw_reward"] = metric["etd_raw_reward"]
                    to_log["etd_loss"] = metric["etd_loss"]
                    to_log["etd_accuracy"] = metric["etd_accuracy"]
                    if config["USE_WANDB"]:
                        batch_log(update_index, to_log, config)
                    local_log(to_log, update_index)

                jax.debug.callback(callback, metric, update_index)

            return (
                policy_state,
                etd_state,
                env_state,
                obs,
                last_done,
                hidden,
                memory,
                memory_length,
                reward_stats,
                rng,
                update_index + 1,
            ), metric

        runner_state = (
            policy_state,
            etd_state,
            env_state,
            obs,
            last_done,
            hidden,
            memory,
            memory_length,
            reward_stats,
            rng,
            jnp.asarray(0, dtype=jnp.int32),
        )
        runner_state, _ = jax.lax.scan(
            update_step, runner_state, None, config["NUM_UPDATES"]
        )
        return {"runner_state": runner_state}

    return train


def run_ppo(args):
    config = {key.upper(): value for key, value in vars(args).items()}
    run_dir = config.get("RESULTS_DIR") or os.path.join(
        "results", f"{config.get('METHOD') or 'etd'}_{config['SEED']}"
    )
    os.makedirs(run_dir, exist_ok=True)
    config["RUN_DIR"] = run_dir
    config["METRICS_PATH"] = os.path.join(run_dir, "metrics.jsonl")
    if config["USE_WANDB"]:
        wandb.init(
            project=config["WANDB_PROJECT"],
            entity=config["WANDB_ENTITY"],
            config=config,
            name=config["WANDB_NAME"],
        )
    if config["DEBUG"]:
        init_local_log(config["METRICS_PATH"])

    rngs = jax.random.split(jax.random.PRNGKey(config["SEED"]), config["NUM_REPEATS"])
    train = jax.jit(make_train(config)) if config["JIT"] else make_train(config)
    train_many = jax.vmap(train)
    start = time.time()
    output = train_many(rngs)
    jax.block_until_ready(output)
    elapsed = time.time() - start
    print("Time to run experiment", elapsed)
    print("SPS:", config["TOTAL_TIMESTEPS"] / elapsed)
    if config["DEBUG"]:
        with open(os.path.join(run_dir, "run_summary.json"), "w", encoding="utf-8") as file:
            json.dump(
                {
                    "total_time": elapsed,
                    "sps": config["TOTAL_TIMESTEPS"] / elapsed,
                    "seed": config["SEED"],
                    "total_timesteps": config["TOTAL_TIMESTEPS"],
                    "num_updates": config["NUM_UPDATES"],
                },
                file,
                indent=2,
            )
        close_local_log()


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--env_name", default="Craftax-Classic-Symbolic-v1")
    parser.add_argument("--supervised", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--extrinsic_reward_scale",
        type=float,
        default=10.0,
        help="Scale task reward in supervised runs to balance intrinsic reward.",
    )
    # PPO settings are shared with the C-TeC port so the protocol matches.
    parser.add_argument("--num_envs", type=int, default=1024)
    parser.add_argument("--total_timesteps", type=lambda x: int(float(x)), default=int(1e9))
    parser.add_argument("--num_steps", type=int, default=64)
    parser.add_argument("--num_minibatches", type=int, default=8)
    parser.add_argument("--update_epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae_lambda", type=float, default=0.8)
    parser.add_argument("--clip_eps", type=float, default=0.2)
    parser.add_argument("--ent_coef", type=float, default=0.01)
    parser.add_argument("--vf_coef", type=float, default=0.5)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--anneal_lr", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--layer_size", type=int, default=512)
    # ETD settings follow the release and the paper's Crafter table.
    parser.add_argument("--etd_lr", type=float, default=1e-4)
    parser.add_argument("--etd_max_grad_norm", type=float, default=0.5)
    parser.add_argument("--etd_update_epochs", type=int, default=4)
    parser.add_argument("--etd_batch_size", type=int, default=512)
    parser.add_argument("--etd_features_dim", type=int, default=256)
    parser.add_argument("--etd_latents_dim", type=int, default=256)
    parser.add_argument("--etd_representation_dim", type=int, default=64)
    parser.add_argument("--etd_mlp_layers", type=int, default=1)
    parser.add_argument(
        "--etd_future_discount",
        type=float,
        default=0.99,
        help="Geometric discount of the positive-pair future offset.",
    )
    parser.add_argument(
        "--etd_loss_fn",
        choices=("infonce", "infonce_backward", "infonce_symmetric"),
        default="infonce_symmetric",
    )
    parser.add_argument("--etd_logsumexp_coef", type=float, default=0.0)
    parser.add_argument("--etd_reward_coeff", type=float, default=1e-2)
    parser.add_argument(
        "--etd_reward_norm",
        choices=_REWARD_NORMS,
        default="standardize",
        help="standardize subtracts the running mean, as in the release.",
    )
    parser.add_argument("--etd_reward_norm_momentum", type=float, default=0.9)
    parser.add_argument("--etd_reward_norm_eps", type=float, default=1e-5)
    parser.add_argument(
        "--etd_memory_size",
        type=int,
        default=10000,
        help="Per-environment episodic memory rows (Craftax-Classic episode cap).",
    )
    parser.add_argument("--etd_memory_chunk", type=int, default=500)
    parser.add_argument("--use_optimistic_resets", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--optimistic_reset_ratio", type=int, default=16)
    parser.add_argument("--debug", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--jit", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--num_repeats", type=int, default=1)
    parser.add_argument("--use_wandb", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--wandb_project")
    parser.add_argument("--wandb_entity")
    parser.add_argument("--wandb_name", default="unknown")
    parser.add_argument("--method")
    parser.add_argument("--results_dir")
    args, rest = parser.parse_known_args(argv)
    if rest:
        raise ValueError(f"Unknown args {rest}")
    if args.seed is None:
        args.seed = np.random.randint(2**31)
    return args


if __name__ == "__main__":
    run_ppo(parse_args(sys.argv[1:]))
