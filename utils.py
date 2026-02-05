"""
Utility functions for the Traffic DDQN project.
"""

import os
import random
import numpy as np
import torch
import pandas as pd
import json
from typing import Dict, Any


def set_seed(seed: int = 42):
    """
    Set all random seeds for reproducibility.
    
    Args:
        seed (int): Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def create_directories():
    """
    Create necessary folders for the project if they don't exist.
    """
    directories = ['checkpoints', 'results', 'models', 'logs']
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
    print("✓ All directories created/verified")


def save_metrics_to_csv(metrics: Dict[str, Any], filepath: str):
    """
    Save evaluation metrics to CSV file.
    
    Args:
        metrics (dict): Dictionary containing metrics
        filepath (str): Path to save CSV file
    """
    df = pd.DataFrame([metrics])
    df.to_csv(filepath, index=False)
    print(f"✓ Metrics saved to {filepath}")


def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load hyperparameters from JSON config file (optional enhancement).
    
    Args:
        config_path (str): Path to config JSON file
        
    Returns:
        dict: Configuration dictionary
    """
    with open(config_path, 'r') as f:
        config = json.load(f)
    return config


def normalize_state(state: np.ndarray, max_queue: int = 20, max_time: int = 60) -> np.ndarray:
    """
    Normalize state values (optional).
    
    Args:
        state (np.ndarray): Raw state array
        max_queue (int): Maximum queue length
        max_time (int): Maximum time since last change
        
    Returns:
        np.ndarray: Normalized state
    """
    normalized = state.copy()
    # Normalize queue lengths (indices 0-3)
    normalized[0:4] = normalized[0:4] / max_queue
    # Normalize current phase (already 0 or 1)
    # Normalize time since last change (index 5)
    normalized[5] = normalized[5] / max_time
    return normalized


def print_training_progress(episode: int, total_episodes: int, episode_reward: float, 
                           avg_reward: float, epsilon: float, avg_queue: float):
    """
    Print formatted training progress.
    
    Args:
        episode (int): Current episode number
        total_episodes (int): Total number of episodes
        episode_reward (float): Reward for current episode
        avg_reward (float): Moving average reward
        epsilon (float): Current epsilon value
        avg_queue (float): Average queue length
    """
    progress = (episode / total_episodes) * 100
    print(f"Episode {episode}/{total_episodes} ({progress:.1f}%) | "
          f"Reward: {episode_reward:.2f} | "
          f"Avg Reward: {avg_reward:.2f} | "
          f"Epsilon: {epsilon:.3f} | "
          f"Avg Queue: {avg_queue:.2f}")


def save_training_log(log_data: list, filepath: str):
    """
    Save training log data to CSV.
    
    Args:
        log_data (list): List of dictionaries containing training metrics
        filepath (str): Path to save CSV file
    """
    df = pd.DataFrame(log_data)
    df.to_csv(filepath, index=False)
    print(f"✓ Training log saved to {filepath}")
