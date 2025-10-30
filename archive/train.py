# train.py
import logging
import os
import sys
import time
from collections import deque
from typing import Any, Dict, List
import pprint


import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from tqdm import tqdm, trange

from agent import D3QN_PER_Agent
from config import MasterConfig
from config import cfg as default_cfg
from trading_environment import TradingEnvironment
import mlflow

from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.evaluation import evaluate_policy

from utils import (
    calculate_normalization_stats,
    load_config,
    load_npz_dataset,
    select_and_arrange_channels,
    set_random_seed,
    setup_logging,
)

from ploting import plot_training_progress, plot_test_distributions

from model import DuelingFeatureExtractor

def evaluate_agent(
    env: TradingEnvironment,
    agent: D3QN_PER_Agent,
    num_episodes: int,
    split_name: str,
    current_episode: int = None,
    env_seed: int = 17,
) -> Dict[str, Any]:
    rewards = []
    pnls = []
    win_rates = []

    env.reset(seed=env_seed)
    logging.info(f"--- Evaluation: {split_name}, episodes={num_episodes} ---")
    for ep in tqdm(range(1, num_episodes + 1), total=num_episodes + 1, desc=f"{split_name} in episodes", leave=False):
        obs, _ = env.reset(seed=None, options=None)
        done = False
        ep_reward = 0.0
        while not done:
            action = agent.select_action(obs, training=False)
            obs, reward, done, _, info = env.step(action)
            ep_reward += reward

        pnl = info.get("episode_realized_pnl", 0.0)
        win_rate = info.get("episode_win_rate", 0.0)

        rewards.append(ep_reward)
        pnls.append(pnl)
        win_rates.append(win_rate)

    metrics = {
        f"{split_name}_mean_reward": np.mean(rewards),
        f"{split_name}_mean_pnl": np.mean(pnls),
        f"{split_name}_win_rate": np.mean(win_rates),
        f"{split_name}_all_pnls": pnls,
    }
    if current_episode is not None:
        episode_info = f" Ep_{current_episode}"
    else:
        episode_info = ""
    logging.info(
        f"---{episode_info} {split_name} Results: mean_reward={metrics[f'{split_name}_mean_reward']:.5f}, "
        f"Mean PnL: {metrics[f'{split_name}_mean_pnl']:.2f}, "
        f"Win rate: {metrics[f'{split_name}_win_rate']:.2%} ---"
    )
    return metrics



from stable_baselines3.common.logger import Logger, KVWriter, make_output_format
import os


class MLflowWriter(KVWriter):
    """
    Класс-адаптер, который логирует ключ-значение из SB3 в MLflow.
    """

    def __init__(self, run_name: str = "sb3_run", experiment_name: str = "RL-Trading"):
        mlflow.set_experiment(experiment_name)
        self.run = mlflow.start_run(run_name=run_name)
        mlflow.set_tracking_uri("http://localhost:5000")

    def write(self, key_values, key_excluded, step: int = 0):
        for key, value in key_values.items():
            if key_excluded[key]:
                continue
            mlflow.log_metric(key, value, step=step)

    def close(self):
        mlflow.end_run()


def main(cfg: MasterConfig = None):
    cfg = cfg or default_cfg
    timestamp = time.strftime("date_%Y%m%d_time_%H%M%S")
    session_name = f"{cfg.project_name}_{timestamp}"
    setup_logging(session_name, cfg)
    set_random_seed(cfg.random_seed)

    models_dir = os.path.join(cfg.paths.model_dir, session_name)
    plots_dir = os.path.join(cfg.paths.plot_dir, session_name)
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    raw_train = load_npz_dataset(
        file_path=cfg.paths.train_data_path,
        name_dataset="Train",
        plot_dir=cfg.paths.plot_dir,
        debug_max_size=cfg.debug.debug_max_size_data,
        plot_examples=cfg.data.plot_examples,
        plot_channel_idx=cfg.data.plot_channel_idx,
        pre_signal_len=cfg.seq.pre_signal_len,
    )

    raw_val = (
        load_npz_dataset(
            file_path=cfg.paths.val_data_path,
            name_dataset="Val",
            plot_dir=cfg.paths.plot_dir,
            debug_max_size=cfg.debug.debug_max_size_data,
            plot_examples=cfg.data.plot_examples,
            plot_channel_idx=cfg.data.plot_channel_idx,
            pre_signal_len=cfg.seq.pre_signal_len,
        )
        if cfg.trainlog.validate_model
        else []
    )

    raw_test = load_npz_dataset(
        file_path=cfg.paths.test_data_path,
        name_dataset="Test",
        plot_dir=cfg.paths.plot_dir,
        debug_max_size=cfg.debug.debug_max_size_data,
        plot_examples=cfg.data.plot_examples,
        plot_channel_idx=cfg.data.plot_channel_idx,
        pre_signal_len=cfg.seq.pre_signal_len,
    )

    train_seqs = process_data(raw_train, "Train", cfg)
    val_seqs = process_data(raw_val, "Val", cfg)
    test_seqs = process_data(raw_test, "Test", cfg)

    if not train_seqs:
        logging.error("No training data – aborting.")
        return

    logging.info(f"Data sizes: train={len(train_seqs)}, val={len(val_seqs)}, test={len(test_seqs)}")

    train_stats = calculate_normalization_stats(
        train_seqs,
        cfg.data.data_channels,
        cfg.data.price_channels,
        cfg.data.volume_channels,
        cfg.data.other_channels,
    )

    env_kwargs = {
        "sequences": train_seqs,
        "stats": train_stats,
        "render_mode": cfg.render_mode,
        "full_seq_len": cfg.seq.full_seq_len,
        "num_features": cfg.seq.num_features,
        "num_actions": cfg.market.num_actions,
        "flat_state_size": cfg.seq.flat_state_size,
        "initial_balance": cfg.market.initial_balance,
        "pre_signal_len": cfg.seq.pre_signal_len,
        "data_channels": cfg.data.data_channels,
        "slippage": cfg.market.slippage,
        "transaction_fee": cfg.market.transaction_fee,
        "agent_session_len": cfg.seq.agent_session_len,
        "agent_history_len": cfg.seq.agent_history_len,
        "input_history_len": cfg.seq.input_history_len,
        "price_channels": cfg.data.price_channels,
        "volume_channels": cfg.data.volume_channels,
        "other_channels": cfg.data.other_channels,
        "action_history_len": cfg.seq.action_history_len,
        "inaction_penalty_ratio": cfg.market.inaction_penalty_ratio,
    }
    print(env_kwargs)
    train_env = TradingEnvironment(**env_kwargs)
    env_kwargs["sequences"] = val_seqs
    val_env = TradingEnvironment(**env_kwargs)


    policy_kwargs = dict(
        features_extractor_class=DuelingFeatureExtractor,
        features_extractor_kwargs=dict(
            input_shape=(cfg.seq.num_features, cfg.seq.input_history_len, 1),
            cnn_maps=cfg.model.cnn_maps,
            cnn_kernels=cfg.model.cnn_kernels,
            cnn_strides=cfg.model.cnn_strides,
            dense_val=cfg.model.dense_val,
            additional_feats=cfg.model.additional_feats,
            dropout_p=cfg.model.dropout_p,
        ),
    )
    print(policy_kwargs)

    train_env_vec = DummyVecEnv([lambda: train_env])
    val_env_vec = DummyVecEnv([lambda: val_env])

    train_env.reset(seed=cfg.global_env_seed)
    
    agent = DQN(
        policy="MlpPolicy",
        env=train_env_vec,
        learning_rate=cfg.rl.learning_rate,
        buffer_size=cfg.per.buffer_size,
        batch_size=cfg.rl.batch_size,
        gamma=cfg.rl.gamma,
        target_update_interval=cfg.rl.target_update_freq,
        exploration_initial_eps=cfg.eps.eps_start,
        exploration_final_eps=cfg.eps.eps_end,
        exploration_fraction=cfg.eps.eps_decay_frames / max(cfg.trainlog.episodes, 1),
        tensorboard_log=models_dir,
        policy_kwargs=policy_kwargs,
        verbose=1,
        device=cfg.device.device,
    )
    writer = MLflowWriter(run_name=session_name, experiment_name='RL-Trading')
    stdwriter = make_output_format("stdout", '/logs')
    logger = Logger(folder=models_dir, 
                    output_formats=[writer, stdwriter]
    )
    agent.set_logger(logger)


    eval_callback = EvalCallback(
        val_env_vec,
        best_model_save_path=models_dir,
        log_path=models_dir,
        eval_freq=cfg.trainlog.val_freq,
        deterministic=True,
        render=False,
    )
    agent.learn(total_timesteps=cfg.trainlog.episodes, callback=eval_callback)


    # agent = D3QN_PER_Agent(
    #     state_shape=(cfg.seq.num_features, cfg.seq.input_history_len, 1),
    #     action_dim=cfg.market.num_actions,
    #     cnn_maps=cfg.model.cnn_maps,
    #     cnn_kernels=cfg.model.cnn_kernels,
    #     cnn_strides=cfg.model.cnn_strides,
    #     dense_val=cfg.model.dense_val,
    #     dense_adv=cfg.model.dense_adv,
    #     additional_feats=cfg.model.additional_feats,
    #     dropout_model=cfg.model.dropout_p,
    #     device=cfg.device.device,
    #     gamma=cfg.rl.gamma,
    #     learning_rate=cfg.rl.learning_rate,
    #     batch_size=cfg.rl.batch_size,
    #     buffer_size=cfg.per.buffer_size,
    #     target_update_freq=cfg.rl.target_update_freq,
    #     train_start=cfg.rl.train_start,
    #     per_alpha=cfg.per.per_alpha,
    #     per_beta_start=cfg.per.per_beta_start,
    #     per_beta_frames=cfg.per.per_beta_frames,
    #     eps_start=cfg.eps.eps_start,
    #     eps_end=cfg.eps.eps_end,
    #     eps_frames=cfg.eps.eps_decay_frames,
    #     epsilon=cfg.per.per_eps,
    #     max_gradient_norm=cfg.rl.max_gradient_norm,
    #     backtest_cache_path=None,
    # )

    episode_rewards_deque = deque(maxlen=cfg.trainlog.plot_moving_avg_window)
    episode_losses_deque = deque(maxlen=cfg.trainlog.plot_moving_avg_window)
    episode_win_rate_deque = deque(maxlen=cfg.trainlog.plot_moving_avg_window)

    history = {
        "episodes": [],
        "rewards": [],
        "mean_rewards_N": [],
        "losses": [],
        "mean_losses_N": [],
        "epsilons": [],
        "win_rates": [],
        "mean_win_rates_N": [],
    }

    best_val_metric = float("-inf")

    counter = trange(1, cfg.trainlog.episodes + 1, desc="Training in episodes", leave=False)
    # for ep in counter:
    #     obs, _ = train_env.reset(seed=None, options=None)
    #     ep_reward = 0.0
    #     ep_losses = []
    #     done = False

    #     while not done:
    #         action = agent.select_action(obs, training=True)
    #         next_obs, reward, done, _, info = train_env.step(action)
    #         agent.store_experience(obs, action, reward, next_obs, done)
    #         loss = agent.learn()
    #         agent.increment_step()
    #         obs = next_obs

    #         ep_reward += reward
    #         if loss is not None:
    #             ep_losses.append(loss)

    #     history["episodes"].append(ep)
    #     history["rewards"].append(ep_reward)

    #     avg_loss = np.mean(ep_losses) if ep_losses else 0.0
    #     history["losses"].append(avg_loss)

    #     episode_rewards_deque.append(ep_reward)
    #     mean_reward_N = float(np.mean(episode_rewards_deque))
    #     history["mean_rewards_N"].append(mean_reward_N)

    #     episode_losses_deque.append(avg_loss)
    #     mean_loss_N = float(np.mean(episode_losses_deque)) if episode_losses_deque else 0.0
    #     history["mean_losses_N"].append(mean_loss_N)

    #     eps_current = agent.eps_end + (agent.eps_start - agent.eps_end) * np.exp(-agent.total_steps / agent.eps_frames)
    #     history["epsilons"].append(eps_current)

    #     episode_win_rate_deque.append(info.get("episode_win_rate", 0.0))
    #     history["win_rates"].append(info.get("episode_win_rate", 0.0))
    #     mean_win_rate_N = float(np.mean(episode_win_rate_deque)) if episode_win_rate_deque else 0.0
    #     history["mean_win_rates_N"].append(mean_win_rate_N)

    #     counter.desc = f"Training loss={avg_loss:.7f}, reward={ep_reward:.5f}"

    #     if val_env and ep % cfg.trainlog.val_freq == 0:
    #         metrics = evaluate_agent(
    #             val_env, agent, min(len(val_seqs), cfg.trainlog.num_val_ep), "Validation", ep, cfg.global_env_seed
    #         )
    #         val_metric = metrics[cfg.trainlog.val_selection_metrics]
    #         if val_metric > best_val_metric:
    #             best_val_metric = val_metric
    #             best_path = os.path.join(models_dir, "best.pth")
    #             agent.save_model(best_path)
    #             logging.info(
    #                 f"New Best model by {cfg.trainlog.val_selection_metrics} = {val_metric:.2f}. Episode = {ep}: {best_path}"
    #             )

    final_path = os.path.join(models_dir, "final.pth")
    agent.save(final_path)
    logging.info(f"Final model saved: {final_path}")
    plot_training_progress(history, plots_dir, cfg.trainlog.plot_moving_avg_window)

    if test_seqs:
        env_kwargs["sequences"] = test_seqs
        test_env = TradingEnvironment(**env_kwargs)
        model_name = "final.pth" if cfg.debug.use_final_model else "best.pth"
        model_path = os.path.join(models_dir, model_name)
        if not os.path.exists(model_path):
            model_path = final_path
        agent.load(model_path)
        logging.info(f"Testing model: {model_path}")

        # test_metrics = evaluate_agent(
        #     test_env, agent, min(len(test_seqs), cfg.trainlog.num_val_ep), "Test", None, cfg.global_env_seed
        # )
        test_metrics = evaluate_policy(agent, test_env)
        plot_test_distributions(test_metrics, plots_dir)
        logging.info("All test plots generated successfully.")

        test_env.close()
    else:
        logging.warning("Test data not found – skipping final evaluation.")

    train_env.close()

    if val_env:
        val_env.close()


if __name__ == "__main__":
    main(cfg=load_config(sys.argv[1]) if len(sys.argv) > 1 else default_cfg)
