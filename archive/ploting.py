
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from tqdm import tqdm, trange
import os
import logging

def plot_training_progress(history: dict, save_dir: str, window_size: int) -> None:
    os.makedirs(save_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")

    episodes = history.get("episodes", [])
    rewards = history.get("rewards", [])
    mean_rewards = history.get("mean_rewards_N", [])
    losses = history.get("losses", [])
    mean_losses = history.get("mean_losses_N", [])
    epsilons = history.get("epsilons", [])
    win_rates = history.get("win_rates", [])
    mean_win_rates = history.get("mean_win_rates_N", [])

    if episodes and rewards:
        plt.figure(figsize=(12, 6))
        sns.lineplot(
            x=episodes,
            y=rewards,
            label="Reward per Episode",
            color="tab:blue",
            alpha=0.3,
            linewidth=1.5,
        )

        if mean_rewards:
            sns.lineplot(
                x=episodes,
                y=mean_rewards,
                label=f"Moving Avg window={window_size}",
                color="tab:blue",
                linestyle="-",
                linewidth=2.5,
            )
        plt.title("Training Rewards over Episodes", fontsize=16, fontweight="bold")
        plt.xlabel("Episode", fontsize=14)
        plt.ylabel("Reward", fontsize=14)
        plt.xticks(fontsize=12)
        plt.yticks(fontsize=12)
        plt.legend(fontsize=12, loc="upper left")
        plt.tight_layout()
        save_path = os.path.join(save_dir, "training_rewards.png")
        plt.savefig(save_path, dpi=300)
        plt.close()
        logging.info(f"Saved reward plot: {save_path}")
    else:
        logging.warning("No 'episodes' or 'rewards' data available to plot the reward graph.")

    if episodes and losses:
        plt.figure(figsize=(12, 6))
        sns.lineplot(
            x=episodes,
            y=losses,
            label="Loss per Episode",
            color="tab:red",
            alpha=0.3,
            linewidth=1.5,
        )
        if mean_losses:
            sns.lineplot(
                x=episodes,
                y=mean_losses,
                label=f"Moving Avg window={window_size}",
                color="tab:red",
                linestyle="--",
                linewidth=2.5,
            )
        plt.title("Training Loss over Episodes", fontsize=16, fontweight="bold")
        plt.xlabel("Episode", fontsize=14)
        plt.ylabel("Loss", fontsize=14)
        plt.xticks(fontsize=12)
        plt.yticks(fontsize=12)
        plt.legend(fontsize=12, loc="upper right")
        plt.tight_layout()
        save_path = os.path.join(save_dir, "training_losses.png")
        plt.savefig(save_path, dpi=300)
        plt.close()
        logging.info(f"Saved loss plot: {save_path}")
    else:
        logging.warning("No 'episodes' or 'losses' data available to plot the loss graph.")

    if episodes and win_rates:
        plt.figure(figsize=(12, 6))
        sns.lineplot(
            x=episodes,
            y=[wr * 100 for wr in win_rates],
            label="Win Rate (%) per Episode",
            color="tab:orange",
            alpha=0.3,
            linewidth=1.5,
        )
        if mean_win_rates:
            sns.lineplot(
                x=episodes,
                y=[wr * 100 for wr in mean_win_rates],
                label=f"Moving Avg window={window_size}",
                color="tab:orange",
                linestyle="--",
                linewidth=2.5,
            )
        plt.title("Training Win Rate (%) over Episodes", fontsize=16, fontweight="bold")
        plt.xlabel("Episode", fontsize=14)
        plt.ylabel("Win Rate (%)", fontsize=14)
        plt.xticks(fontsize=12)
        plt.yticks(fontsize=12)
        plt.legend(fontsize=12, loc="upper right")
        plt.ylim(-5, 105)
        plt.tight_layout()
        save_path = os.path.join(save_dir, "training_win_rate.png")
        plt.savefig(save_path, dpi=300)
        plt.close()
        logging.info(f"Saved Win Rate plot: {save_path}")
    else:
        logging.warning("No 'episodes' or 'Win Rate' data available to generate the Win Rate plot.")

    if episodes and epsilons:
        plt.figure(figsize=(12, 6))
        sns.lineplot(
            x=episodes,
            y=epsilons,
            label="Epsilon (ε)",
            color="tab:green",
            linewidth=2.0,
        )
        plt.title("Epsilon Decay over Episodes", fontsize=16, fontweight="bold")
        plt.xlabel("Episode", fontsize=14)
        plt.ylabel("Epsilon (ε)", fontsize=14)
        plt.xticks(fontsize=12)
        plt.yticks(fontsize=12)
        plt.legend(fontsize=12, loc="upper right")
        plt.tight_layout()
        save_path = os.path.join(save_dir, "epsilon_decay.png")
        plt.savefig(save_path, dpi=300)
        plt.close()
        logging.info(f"Saved epsilon-greedy plot: {save_path}")
    else:
        logging.info("No 'epsilons' data available – skipping epsilon plot.")



def plot_test_distributions(test_metrics: dict, plots_dir: str) -> None:
    os.makedirs(plots_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")
    logging.info(f"Starting to generate test distribution plots in: {plots_dir}")

    if "Test_all_pnls" in test_metrics and test_metrics["Test_all_pnls"]:
        plt.figure(figsize=(10, 6))
        sns.histplot(
            test_metrics["Test_all_pnls"],
            kde=True,
            bins=30,
            color="tab:blue",
            edgecolor="black",
            alpha=0.7,
        )
        plt.title("Distribution of Test PnL", fontsize=16, fontweight="bold")
        plt.xlabel("PnL per Episode", fontsize=14)
        plt.ylabel("Frequency", fontsize=14)
        plt.xticks(fontsize=12)
        plt.yticks(fontsize=12)
        plt.tight_layout()
        save_path = os.path.join(plots_dir, "test_pnl_distribution.png")
        plt.savefig(save_path, dpi=300)
        plt.close()
        logging.info(f"Saved PnL distribution plot: {save_path}")
    else:
        logging.warning("Test_all_pnls is missing or empty – skipping PnL plot.")

    if "Test_all_reward" in test_metrics and test_metrics["Test_all_reward"]:
        plt.figure(figsize=(10, 6))
        sns.histplot(
            test_metrics["Test_all_reward"],
            kde=True,
            bins=30,
            color="tab:green",
            edgecolor="black",
            alpha=0.7,
        )
        plt.title("Distribution of Test Rewards", fontsize=16, fontweight="bold")
        plt.xlabel("Reward per Episode", fontsize=14)
        plt.ylabel("Frequency", fontsize=14)
        plt.xticks(fontsize=12)
        plt.yticks(fontsize=12)
        plt.tight_layout()
        save_path = os.path.join(plots_dir, "test_reward_distribution.png")
        plt.savefig(save_path, dpi=300)
        plt.close()
        logging.info(f"Reward distribution plot saved: {save_path}")
    else:
        logging.warning("Test_all_reward is missing or empty – skipping Reward plot.")

    if "Test_all_win_rate" in test_metrics and test_metrics["Test_all_win_rate"]:
        plt.figure(figsize=(10, 6))
        sns.histplot(
            [wr * 100 for wr in test_metrics["Test_all_win_rate"]],
            kde=True,
            bins=30,
            color="tab:purple",
            edgecolor="black",
            alpha=0.7,
        )
        plt.title("Distribution of Test Win Rate (%)", fontsize=16, fontweight="bold")
        plt.xlabel("Win Rate (%) per Episode", fontsize=14)
        plt.ylabel("Frequency", fontsize=14)
        plt.xticks(fontsize=12)
        plt.yticks(fontsize=12)
        plt.tight_layout()
        save_path = os.path.join(plots_dir, "test_win_rate_distribution.png")
        plt.savefig(save_path, dpi=300)
        plt.close()
        logging.info(f"Win Rate distribution plot saved: {save_path}")
    else:
        logging.warning("Test_all_win_rate is missing or empty – skipping Win Rate plot.")
