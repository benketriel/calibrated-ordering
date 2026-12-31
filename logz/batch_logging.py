import json
import os
import time

import jax.numpy as jnp
import numpy as np
import wandb

batch_logs = {}
log_times = []

# ---------------------------------------------------------------------------
# Local metrics logging (metrics.jsonl inside a run directory).
# Shared by the PPO training scripts so
# every experiment writes a comparable per-update JSONL alongside its W&B run.
# ---------------------------------------------------------------------------
_local_log_file = None


def init_local_log(path):
    """Open (append) the metrics.jsonl file at ``path``, creating parent dirs."""
    global _local_log_file
    os.makedirs(os.path.dirname(path), exist_ok=True)
    _local_log_file = open(path, "a", encoding="utf-8")


def local_log(to_log, update_step):
    """Append one JSON line for this update step. No-op if logging not initialized."""
    global _local_log_file
    if _local_log_file is None:
        return
    row = {"update_step": int(update_step)}
    for key, value in to_log.items():
        if hasattr(value, "item") and getattr(value, "size", 1) == 1:
            value = value.item()
        elif hasattr(value, "tolist"):
            value = value.tolist()
        row[key] = value
    _local_log_file.write(json.dumps(row) + "\n")
    _local_log_file.flush()


def close_local_log():
    global _local_log_file
    if _local_log_file is not None:
        _local_log_file.close()
        _local_log_file = None


def create_log_dict(info, config):
    to_log = {
        "episode_return": info["returned_episode_returns"],
        "episode_length": info["returned_episode_lengths"],
    }
    if "returned_raw_episode_returns" in info:
        to_log["raw_episode_return"] = info["returned_raw_episode_returns"]

    sum_achievements = 0
    for k, v in info.items():
        if "achievements" in k.lower():
            to_log[k] = v
            sum_achievements += v / 100.0

    to_log["achievements"] = sum_achievements

    if "score" in info:
        to_log["score"] = info["score"]

    if config.get("TRAIN_ICM") or config.get("USE_RND") or config.get("USE_CTEC"):
        to_log["intrinsic_reward"] = info["reward_i"]
        to_log["extrinsic_reward"] = info["reward_e"]

        if config.get("TRAIN_ICM"):
            to_log["icm_inverse_loss"] = info["icm_inverse_loss"]
            to_log["icm_forward_loss"] = info["icm_forward_loss"]
        elif config.get("USE_RND"):
            to_log["rnd_loss"] = info["rnd_loss"]

    return to_log


def batch_log(update_step, log, config):
    update_step = int(update_step)
    if update_step not in batch_logs:
        batch_logs[update_step] = []

    batch_logs[update_step].append(log)

    if len(batch_logs[update_step]) == config["NUM_REPEATS"]:
        agg_logs = {}
        for key in batch_logs[update_step][0]:
            agg = []
            if key in ["goal_heatmap"]:
                agg = [batch_logs[update_step][0][key]]
            else:
                for i in range(config["NUM_REPEATS"]):
                    val = batch_logs[update_step][i][key]
                    if not jnp.isnan(val):
                        agg.append(val)

            if len(agg) > 0:
                if key in [
                    "episode_length",
                    "episode_return",
                    "exploration_bonus",
                    "e_mean",
                    "e_std",
                    "rnd_loss",
                ]:
                    agg_logs[key] = np.mean(agg)
                else:
                    agg_logs[key] = np.array(agg)

        log_times.append(time.time())

        if config["DEBUG"]:
            if len(log_times) == 1:
                print("Started logging")
            elif len(log_times) > 1:
                dt = log_times[-1] - log_times[-2]
                steps_between_updates = (
                    config["NUM_STEPS"] * config["NUM_ENVS"] * config["NUM_REPEATS"]
                )
                sps = steps_between_updates / dt
                agg_logs["sps"] = sps

        wandb.log(agg_logs)
