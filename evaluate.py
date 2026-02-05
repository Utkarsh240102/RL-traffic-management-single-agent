"""
Evaluation script for DDQN Traffic Controller with baseline comparisons.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List
import pandas as pd

from environment import TrafficEnvironment
from agent import DDQNAgent
import config


def evaluate_agent(env: TrafficEnvironment, 
                   agent: DDQNAgent,
                   num_episodes: int = None) -> Dict:
    """
    Evaluate trained DDQN agent.
    
    Args:
        env (TrafficEnvironment): Traffic environment
        agent (DDQNAgent): Trained DDQN agent
        num_episodes (int): Number of evaluation episodes
        
    Returns:
        dict: Evaluation metrics
    """
    num_episodes = num_episodes if num_episodes else config.EVAL_EPISODES
    
    print(f"\nEvaluating DDQN Agent ({num_episodes} episodes)...")
    
    rewards = []
    waiting_times = []
    avg_queues = []
    vehicles_served_list = []
    num_switches_list = []
    
    for episode in range(num_episodes):
        state = env.reset()
        episode_reward = 0.0
        done = False
        num_switches = 0
        prev_phase = env.current_phase
        
        while not done:
            # Select action greedily (no exploration)
            action = agent.select_action(state, training=False)
            
            # Execute action
            next_state, reward, done, info = env.step(action)
            
            episode_reward += reward
            
            # Count phase switches
            if env.current_phase != prev_phase:
                num_switches += 1
                prev_phase = env.current_phase
            
            state = next_state
        
        # Collect metrics
        rewards.append(episode_reward)
        avg_queues.append(info['avg_queue'])
        vehicles_served = info['vehicles_served']
        vehicles_served_list.append(vehicles_served)
        num_switches_list.append(num_switches)
        
        # Calculate average waiting time per vehicle
        total_waiting = env.get_total_waiting_time()
        avg_waiting = total_waiting / max(1, vehicles_served)
        waiting_times.append(avg_waiting)
    
    metrics = {
        'avg_reward': np.mean(rewards),
        'std_reward': np.std(rewards),
        'avg_waiting_time': np.mean(waiting_times),
        'std_waiting_time': np.std(waiting_times),
        'avg_queue_length': np.mean(avg_queues),
        'std_queue_length': np.std(avg_queues),
        'avg_throughput': np.mean(vehicles_served_list),
        'avg_switches': np.mean(num_switches_list)
    }
    
    print(f"  Average Waiting Time: {metrics['avg_waiting_time']:.2f}s (±{metrics['std_waiting_time']:.2f})")
    print(f"  Average Queue Length: {metrics['avg_queue_length']:.2f} (±{metrics['std_queue_length']:.2f})")
    print(f"  Average Throughput: {metrics['avg_throughput']:.1f} vehicles")
    print(f"  Average Phase Switches: {metrics['avg_switches']:.1f}")
    
    return metrics


def evaluate_fixed_time(env: TrafficEnvironment, num_episodes: int = None) -> Dict:
    """
    Evaluate fixed-time controller baseline.
    
    30 seconds North-South green, then 30 seconds East-West green.
    
    Args:
        env (TrafficEnvironment): Traffic environment
        num_episodes (int): Number of evaluation episodes
        
    Returns:
        dict: Evaluation metrics
    """
    num_episodes = num_episodes if num_episodes else config.EVAL_EPISODES
    
    print(f"\nEvaluating Fixed-Time Controller ({num_episodes} episodes)...")
    
    rewards = []
    waiting_times = []
    avg_queues = []
    vehicles_served_list = []
    num_switches_list = []
    
    # Fixed cycle: 30 seconds per phase = 6 timesteps (each timestep is 5 seconds)
    phase_duration = 6  # timesteps
    
    for episode in range(num_episodes):
        state = env.reset()
        episode_reward = 0.0
        done = False
        timestep_count = 0
        num_switches = 0
        
        while not done:
            # Determine action based on fixed schedule
            if timestep_count % (phase_duration * 2) < phase_duration:
                # First half of cycle: maintain North-South
                desired_phase = 0
            else:
                # Second half of cycle: maintain East-West
                desired_phase = 1
            
            # Switch if needed
            if env.current_phase != desired_phase:
                action = 1  # Switch
                num_switches += 1
            else:
                action = 0  # Keep
            
            # Execute action
            next_state, reward, done, info = env.step(action)
            
            episode_reward += reward
            timestep_count += 1
            state = next_state
        
        # Collect metrics
        rewards.append(episode_reward)
        avg_queues.append(info['avg_queue'])
        vehicles_served = info['vehicles_served']
        vehicles_served_list.append(vehicles_served)
        num_switches_list.append(num_switches)
        
        # Calculate average waiting time per vehicle
        total_waiting = env.get_total_waiting_time()
        avg_waiting = total_waiting / max(1, vehicles_served)
        waiting_times.append(avg_waiting)
    
    metrics = {
        'avg_reward': np.mean(rewards),
        'std_reward': np.std(rewards),
        'avg_waiting_time': np.mean(waiting_times),
        'std_waiting_time': np.std(waiting_times),
        'avg_queue_length': np.mean(avg_queues),
        'std_queue_length': np.std(avg_queues),
        'avg_throughput': np.mean(vehicles_served_list),
        'avg_switches': np.mean(num_switches_list)
    }
    
    print(f"  Average Waiting Time: {metrics['avg_waiting_time']:.2f}s (±{metrics['std_waiting_time']:.2f})")
    print(f"  Average Queue Length: {metrics['avg_queue_length']:.2f} (±{metrics['std_queue_length']:.2f})")
    print(f"  Average Throughput: {metrics['avg_throughput']:.1f} vehicles")
    print(f"  Average Phase Switches: {metrics['avg_switches']:.1f}")
    
    return metrics


def evaluate_random(env: TrafficEnvironment, num_episodes: int = None) -> Dict:
    """
    Evaluate random policy baseline.
    
    Randomly choose between keep/switch at each timestep.
    
    Args:
        env (TrafficEnvironment): Traffic environment
        num_episodes (int): Number of evaluation episodes
        
    Returns:
        dict: Evaluation metrics
    """
    num_episodes = num_episodes if num_episodes else config.EVAL_EPISODES
    
    print(f"\nEvaluating Random Policy ({num_episodes} episodes)...")
    
    rewards = []
    waiting_times = []
    avg_queues = []
    vehicles_served_list = []
    num_switches_list = []
    
    for episode in range(num_episodes):
        state = env.reset()
        episode_reward = 0.0
        done = False
        num_switches = 0
        prev_phase = env.current_phase
        
        while not done:
            # Random action
            action = np.random.randint(0, 2)
            
            # Execute action
            next_state, reward, done, info = env.step(action)
            
            episode_reward += reward
            
            # Count phase switches
            if env.current_phase != prev_phase:
                num_switches += 1
                prev_phase = env.current_phase
            
            state = next_state
        
        # Collect metrics
        rewards.append(episode_reward)
        avg_queues.append(info['avg_queue'])
        vehicles_served = info['vehicles_served']
        vehicles_served_list.append(vehicles_served)
        num_switches_list.append(num_switches)
        
        # Calculate average waiting time per vehicle
        total_waiting = env.get_total_waiting_time()
        avg_waiting = total_waiting / max(1, vehicles_served)
        waiting_times.append(avg_waiting)
    
    metrics = {
        'avg_reward': np.mean(rewards),
        'std_reward': np.std(rewards),
        'avg_waiting_time': np.mean(waiting_times),
        'std_waiting_time': np.std(waiting_times),
        'avg_queue_length': np.mean(avg_queues),
        'std_queue_length': np.std(avg_queues),
        'avg_throughput': np.mean(vehicles_served_list),
        'avg_switches': np.mean(num_switches_list)
    }
    
    print(f"  Average Waiting Time: {metrics['avg_waiting_time']:.2f}s (±{metrics['std_waiting_time']:.2f})")
    print(f"  Average Queue Length: {metrics['avg_queue_length']:.2f} (±{metrics['std_queue_length']:.2f})")
    print(f"  Average Throughput: {metrics['avg_throughput']:.1f} vehicles")
    print(f"  Average Phase Switches: {metrics['avg_switches']:.1f}")
    
    return metrics


def evaluate_greedy(env: TrafficEnvironment, num_episodes: int = None) -> Dict:
    """
    Evaluate greedy policy baseline.
    
    Always switch to direction with longest total queue.
    Minimum 5 seconds (1 timestep) before next switch.
    
    Args:
        env (TrafficEnvironment): Traffic environment
        num_episodes (int): Number of evaluation episodes
        
    Returns:
        dict: Evaluation metrics
    """
    num_episodes = num_episodes if num_episodes else config.EVAL_EPISODES
    
    print(f"\nEvaluating Greedy Policy ({num_episodes} episodes)...")
    
    rewards = []
    waiting_times = []
    avg_queues = []
    vehicles_served_list = []
    num_switches_list = []
    
    for episode in range(num_episodes):
        state = env.reset()
        episode_reward = 0.0
        done = False
        num_switches = 0
        timesteps_since_switch = 0
        
        while not done:
            # Calculate total queue for each phase
            ns_queue = len(env.queues[0]) + len(env.queues[1])  # North + South
            ew_queue = len(env.queues[2]) + len(env.queues[3])  # East + West
            
            # Determine which phase should be active
            if ew_queue > ns_queue:
                desired_phase = 1  # East-West
            else:
                desired_phase = 0  # North-South
            
            # Switch if needed and minimum time has passed
            if env.current_phase != desired_phase and timesteps_since_switch >= 1:
                action = 1  # Switch
                num_switches += 1
                timesteps_since_switch = 0
            else:
                action = 0  # Keep
                timesteps_since_switch += 1
            
            # Execute action
            next_state, reward, done, info = env.step(action)
            
            episode_reward += reward
            state = next_state
        
        # Collect metrics
        rewards.append(episode_reward)
        avg_queues.append(info['avg_queue'])
        vehicles_served = info['vehicles_served']
        vehicles_served_list.append(vehicles_served)
        num_switches_list.append(num_switches)
        
        # Calculate average waiting time per vehicle
        total_waiting = env.get_total_waiting_time()
        avg_waiting = total_waiting / max(1, vehicles_served)
        waiting_times.append(avg_waiting)
    
    metrics = {
        'avg_reward': np.mean(rewards),
        'std_reward': np.std(rewards),
        'avg_waiting_time': np.mean(waiting_times),
        'std_waiting_time': np.std(waiting_times),
        'avg_queue_length': np.mean(avg_queues),
        'std_queue_length': np.std(avg_queues),
        'avg_throughput': np.mean(vehicles_served_list),
        'avg_switches': np.mean(num_switches_list)
    }
    
    print(f"  Average Waiting Time: {metrics['avg_waiting_time']:.2f}s (±{metrics['std_waiting_time']:.2f})")
    print(f"  Average Queue Length: {metrics['avg_queue_length']:.2f} (±{metrics['std_queue_length']:.2f})")
    print(f"  Average Throughput: {metrics['avg_throughput']:.1f} vehicles")
    print(f"  Average Phase Switches: {metrics['avg_switches']:.1f}")
    
    return metrics


def plot_training_curves(rewards_history: List[float], save_path: str = 'results/training_curves.png'):
    """
    Plot episode rewards over training with moving average.
    
    Args:
        rewards_history (list): List of episode rewards
        save_path (str): Path to save plot
    """
    plt.figure(figsize=(12, 6))
    
    episodes = range(1, len(rewards_history) + 1)
    
    # Plot raw rewards
    plt.plot(episodes, rewards_history, alpha=0.3, color='blue', label='Episode Reward')
    
    # Calculate and plot moving average (window=50)
    window = 50
    if len(rewards_history) >= window:
        moving_avg = np.convolve(rewards_history, np.ones(window)/window, mode='valid')
        moving_avg_episodes = range(window, len(rewards_history) + 1)
        plt.plot(moving_avg_episodes, moving_avg, color='red', linewidth=2, label=f'Moving Average ({window} episodes)')
    
    plt.xlabel('Episode', fontsize=12)
    plt.ylabel('Total Reward', fontsize=12)
    plt.title('DDQN Training Progress', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Training curves saved to {save_path}")
    plt.close()


def plot_comparison(ddqn_metrics: Dict, baseline_metrics: Dict, save_path: str = 'results/comparison.png'):
    """
    Bar chart comparing DDQN vs baseline policies.
    
    Args:
        ddqn_metrics (dict): DDQN evaluation metrics
        baseline_metrics (dict): Dictionary of baseline metrics
        save_path (str): Path to save plot
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    methods = ['DDQN', 'Fixed-Time', 'Random', 'Greedy']
    waiting_times = [
        ddqn_metrics['avg_waiting_time'],
        baseline_metrics['fixed']['avg_waiting_time'],
        baseline_metrics['random']['avg_waiting_time'],
        baseline_metrics['greedy']['avg_waiting_time']
    ]
    queue_lengths = [
        ddqn_metrics['avg_queue_length'],
        baseline_metrics['fixed']['avg_queue_length'],
        baseline_metrics['random']['avg_queue_length'],
        baseline_metrics['greedy']['avg_queue_length']
    ]
    
    colors = ['#2ecc71', '#3498db', '#e74c3c', '#f39c12']
    
    # Plot average waiting time
    axes[0].bar(methods, waiting_times, color=colors, edgecolor='black', linewidth=1.5)
    axes[0].set_ylabel('Average Waiting Time (seconds)', fontsize=12)
    axes[0].set_title('Average Waiting Time per Vehicle', fontsize=13, fontweight='bold')
    axes[0].grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for i, v in enumerate(waiting_times):
        axes[0].text(i, v + max(waiting_times) * 0.02, f'{v:.1f}s', 
                    ha='center', va='bottom', fontweight='bold')
    
    # Plot average queue length
    axes[1].bar(methods, queue_lengths, color=colors, edgecolor='black', linewidth=1.5)
    axes[1].set_ylabel('Average Queue Length (vehicles)', fontsize=12)
    axes[1].set_title('Average Queue Length', fontsize=13, fontweight='bold')
    axes[1].grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for i, v in enumerate(queue_lengths):
        axes[1].text(i, v + max(queue_lengths) * 0.02, f'{v:.2f}', 
                    ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Comparison plot saved to {save_path}")
    plt.close()


def plot_queue_dynamics(env: TrafficEnvironment, agent: DDQNAgent, save_path: str = 'results/queue_dynamics.png'):
    """
    Plot queue lengths over one episode with phase changes marked.
    
    Args:
        env (TrafficEnvironment): Traffic environment
        agent (DDQNAgent): Trained agent
        save_path (str): Path to save plot
    """
    state = env.reset()
    done = False
    
    queue_history = {'North': [], 'South': [], 'East': [], 'West': []}
    phase_history = []
    timesteps = []
    timestep = 0
    
    # Run one episode
    while not done:
        action = agent.select_action(state, training=False)
        next_state, reward, done, info = env.step(action)
        
        # Record queue lengths
        queue_history['North'].append(len(env.queues[0]))
        queue_history['South'].append(len(env.queues[1]))
        queue_history['East'].append(len(env.queues[2]))
        queue_history['West'].append(len(env.queues[3]))
        phase_history.append(env.current_phase)
        timesteps.append(timestep)
        
        state = next_state
        timestep += 1
    
    # Plot
    plt.figure(figsize=(14, 7))
    
    # Plot queue lengths
    plt.plot(timesteps, queue_history['North'], label='North', linewidth=2, marker='o', markersize=2)
    plt.plot(timesteps, queue_history['South'], label='South', linewidth=2, marker='o', markersize=2)
    plt.plot(timesteps, queue_history['East'], label='East', linewidth=2, marker='o', markersize=2)
    plt.plot(timesteps, queue_history['West'], label='West', linewidth=2, marker='o', markersize=2)
    
    # Mark phase changes
    prev_phase = phase_history[0]
    for i, phase in enumerate(phase_history):
        if phase != prev_phase:
            plt.axvline(x=i, color='red', linestyle='--', alpha=0.5, linewidth=1)
            prev_phase = phase
    
    # Add background shading for phases
    for i in range(len(phase_history)):
        if phase_history[i] == 0:  # North-South green
            plt.axvspan(i, i+1, alpha=0.05, color='green')
        else:  # East-West green
            plt.axvspan(i, i+1, alpha=0.05, color='blue')
    
    plt.xlabel('Timestep', fontsize=12)
    plt.ylabel('Queue Length (vehicles)', fontsize=12)
    plt.title('Queue Dynamics Over One Episode (DDQN Agent)', fontsize=14, fontweight='bold')
    plt.legend(loc='best')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Queue dynamics plot saved to {save_path}")
    plt.close()
