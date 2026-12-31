"""PPO implementation of C-TeC for Craftax.

The temporal contrastive objective, Monte-Carlo C-TeC reward, recurrent policy,
and Craftax defaults are ported from commit e7d64b4 on the authors' public
``craftax`` branch (github.com/FaisalAhmed0/c-tec, Mohamed et al.). Environment
and logging glue use this repository's common interfaces so every comparison
shares the same protocol. The PPO learner is adapted from Craftax Baselines,
which in turn adapts PureJaxRL by Chris Lu (github.com/luchris429/purejaxrl).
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
from models.ctec import (
    CTECActorCriticRNN,
    CTECContrastiveModel,
    ctec_infonce_loss,
    ctec_intrinsic_reward,
)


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
    future_obs: jax.Array
    info: dict


def _sample_discounted_future(rng, obs, done, discount):
    """Sample a future state from the rollout without crossing an episode."""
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
    valid = (target >= source) & (target <= episode_end[:, :, None])
    offset = jnp.maximum(target - source, 0)
    logits = jnp.where(valid, offset * jnp.log(discount), -jnp.inf)
    sampled_index = jax.random.categorical(rng, logits, axis=-1)

    def gather_environment(env_obs, env_indices):
        return env_obs[env_indices]

    return jax.vmap(gather_environment, in_axes=(1, 1), out_axes=1)(
        obs, sampled_index
    )


def _monte_carlo_ctec_reward(sa_rep, state_rep, done, discount):
    """Discounted distances to all later states in the same rollout episode.

    This is the factorized equivalent of the nested scans in the released
    implementation: the two encoders are evaluated once and their all-pairs
    L2 distances are then accumulated with geometric weights.
    """
    num_steps = sa_rep.shape[0]
    # [time, future_time, env], without materializing a representation axis.
    dot = jnp.einsum("tnd,knd->tkn", sa_rep, state_rep)
    sa_norm = jnp.square(sa_rep).sum(-1)[:, None, :]
    state_norm = jnp.square(state_rep).sum(-1)[None, :, :]
    distance = jnp.sqrt(jnp.maximum(sa_norm + state_norm - 2.0 * dot, 1e-12))

    time = jnp.arange(num_steps)
    delta = time[None, :] - time[:, None]
    is_later = delta > 0
    # The episode id at observation t changes only after transition t-1 ended.
    episode_id = jnp.cumsum(
        jnp.concatenate([jnp.zeros_like(done[:1]), done[:-1]], axis=0), axis=0
    )
    same_episode = episode_id[:, None, :] == episode_id[None, :, :]
    weights = jnp.where(is_later, discount ** jnp.maximum(delta - 1, 0), 0.0)
    return (distance * weights[:, :, None] * same_episode).sum(axis=1)


def make_train(config):
    config["NUM_UPDATES"] = (
        config["TOTAL_TIMESTEPS"] // config["NUM_STEPS"] // config["NUM_ENVS"]
    )
    if config["NUM_ENVS"] % config["NUM_MINIBATCHES"] != 0:
        raise ValueError("C-TeC recurrent minibatches require NUM_ENVS divisible by NUM_MINIBATCHES")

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

        contrastive = CTECContrastiveModel(
            action_dim=num_actions,
            representation_dim=config["CTEC_REPRESENTATION_DIM"],
            hidden_size=config["CTEC_LAYER_SIZE"],
            num_layers=config["CTEC_NUM_LAYERS"],
            normalize_representations=config["CTEC_NORMALIZE_REPRESENTATIONS"],
        )
        contrastive_obs = jnp.zeros(
            (1, *obs_shape), dtype=jnp.float32
        )
        rng, key = jax.random.split(rng)
        contrastive_params = contrastive.init(
            key, contrastive_obs, jnp.zeros((1,), dtype=jnp.int32), contrastive_obs
        )
        contrastive_tx = optax.chain(
            optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
            optax.adam(config["CTEC_LR"], eps=1e-5),
        )
        contrastive_state = TrainState.create(
            apply_fn=contrastive.apply,
            params=contrastive_params,
            tx=contrastive_tx,
        )

        rng, key = jax.random.split(rng)
        obs, env_state = env.reset(key, env_params)
        last_done = jnp.zeros((config["NUM_ENVS"],), dtype=bool)

        def update_step(runner_state, unused):
            (
                policy_state,
                contrastive_state,
                env_state,
                obs,
                last_done,
                hidden,
                rng,
                update_index,
            ) = runner_state
            rollout_hidden = hidden

            def env_step(step_state, unused):
                policy_state, env_state, obs, last_done, hidden, rng = step_state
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
                transition = Transition(
                    reset=last_done,
                    done=done,
                    action=action,
                    value=value,
                    reward_e=reward_e,
                    reward_i=jnp.zeros_like(reward_e),
                    reward=reward_e,
                    log_prob=log_prob,
                    obs=obs,
                    future_obs=obs,
                    info=info,
                )
                return (
                    policy_state,
                    env_state,
                    next_obs,
                    done,
                    hidden,
                    rng,
                ), transition

            step_state = (
                policy_state,
                env_state,
                obs,
                last_done,
                hidden,
                rng,
            )
            step_state, trajectory = jax.lax.scan(
                env_step, step_state, None, config["NUM_STEPS"]
            )
            policy_state, env_state, obs, last_done, hidden, rng = step_state

            rng, future_key = jax.random.split(rng)
            future_obs = _sample_discounted_future(
                future_key,
                trajectory.obs,
                trajectory.done,
                config["CTEC_DISCOUNT"],
            )
            flat_obs = trajectory.obs.reshape((-1,) + obs_shape)
            flat_action = trajectory.action.reshape(-1)
            if config["CTEC_USE_MC_REWARD"]:
                sa_rep, state_rep = contrastive.apply(
                    contrastive_state.params, flat_obs, flat_action, flat_obs
                )
                representation_shape = (
                    config["NUM_STEPS"],
                    config["NUM_ENVS"],
                    config["CTEC_REPRESENTATION_DIM"],
                )
                intrinsic = _monte_carlo_ctec_reward(
                    sa_rep.reshape(representation_shape),
                    state_rep.reshape(representation_shape),
                    trajectory.done,
                    config["CTEC_REWARD_DISCOUNT"],
                )
            else:
                flat_future = future_obs.reshape((-1,) + obs_shape)
                sa_rep, future_rep = contrastive.apply(
                    contrastive_state.params, flat_obs, flat_action, flat_future
                )
                intrinsic = ctec_intrinsic_reward(sa_rep, future_rep).reshape(
                    config["NUM_STEPS"], config["NUM_ENVS"]
                )
            intrinsic = jax.lax.stop_gradient(intrinsic)
            reward = trajectory.reward_e + config["CTEC_REWARD_COEFF"] * intrinsic
            trajectory = trajectory._replace(
                reward_i=intrinsic, reward=reward, future_obs=future_obs
            )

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
                policy_state, contrastive_state, rng = epoch_state
                rng, permutation_key = jax.random.split(rng)
                permutation = jax.random.permutation(
                    permutation_key, config["NUM_ENVS"]
                )
                envs_per_minibatch = config["NUM_ENVS"] // config["NUM_MINIBATCHES"]
                minibatch_indices = permutation.reshape(
                    config["NUM_MINIBATCHES"], envs_per_minibatch
                )

                def update_minibatch(states, env_indices):
                    policy_state, contrastive_state = states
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

                    def contrastive_loss(params):
                        minibatch_obs = batch.obs.reshape((-1,) + obs_shape)
                        minibatch_future = batch.future_obs.reshape((-1,) + obs_shape)
                        minibatch_action = batch.action.reshape(-1)
                        sa, future = contrastive.apply(
                            params,
                            minibatch_obs,
                            minibatch_action,
                            minibatch_future,
                        )
                        return ctec_infonce_loss(sa, future)

                    ctec_loss, ctec_grad = jax.value_and_grad(contrastive_loss)(
                        contrastive_state.params
                    )
                    contrastive_state = contrastive_state.apply_gradients(
                        grads=ctec_grad
                    )
                    losses = (policy_total, *policy_aux, ctec_loss)
                    return (policy_state, contrastive_state), losses

                (policy_state, contrastive_state), losses = jax.lax.scan(
                    update_minibatch,
                    (policy_state, contrastive_state),
                    minibatch_indices,
                )
                return (policy_state, contrastive_state, rng), losses

            (policy_state, contrastive_state, rng), losses = jax.lax.scan(
                update_epoch,
                (policy_state, contrastive_state, rng),
                None,
                config["UPDATE_EPOCHS"],
            )

            completed = trajectory.info["returned_episode"]
            denominator = jnp.maximum(completed.sum(), 1)
            metric = jax.tree.map(
                lambda x: (x * completed).sum() / denominator, trajectory.info
            )
            metric["reward_i"] = intrinsic.mean()
            metric["reward_e"] = trajectory.reward_e.mean()
            metric["ctec_loss"] = losses[-1].mean()

            if config["DEBUG"]:
                def callback(metric, update_index):
                    to_log = create_log_dict(metric, config)
                    to_log["ctec_loss"] = metric["ctec_loss"]
                    if config["USE_WANDB"]:
                        batch_log(update_index, to_log, config)
                    local_log(to_log, update_index)

                jax.debug.callback(callback, metric, update_index)

            return (
                policy_state,
                contrastive_state,
                env_state,
                obs,
                last_done,
                hidden,
                rng,
                update_index + 1,
            ), metric

        runner_state = (
            policy_state,
            contrastive_state,
            env_state,
            obs,
            last_done,
            hidden,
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
        "results", f"{config.get('METHOD') or 'ctec'}_{config['SEED']}"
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
    parser.add_argument("--ctec_lr", type=float, default=3e-4)
    parser.add_argument("--ctec_layer_size", type=int, default=1024)
    parser.add_argument("--ctec_num_layers", type=int, default=3)
    parser.add_argument("--ctec_representation_dim", type=int, default=64)
    parser.add_argument("--ctec_discount", type=float, default=0.3)
    parser.add_argument("--ctec_reward_discount", type=float, default=0.3)
    parser.add_argument(
        "--ctec_use_mc_reward",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use the released discounted Monte-Carlo C-TeC reward.",
    )
    parser.add_argument("--ctec_reward_coeff", type=float, default=1.0)
    parser.add_argument(
        "--ctec_normalize_representations",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--use_ctec", action=argparse.BooleanOptionalAction, default=True)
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
