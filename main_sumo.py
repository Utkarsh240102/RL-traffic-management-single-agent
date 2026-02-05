"""
Main entry point for Traffic DDQN Project with SUMO Integration.

This script runs the traffic management system using SUMO (Simulation of Urban MObility)
for realistic traffic simulation instead of the simple environment.
"""

import numpy as np
import torch
import os
import time
import argparse

from sumo_environment import SumoTrafficEnvironment
from agent import DDQNAgent
from train import train_ddqn
from evaluate import (plot_training_curves, plot_comparison)
from utils import set_seed, create_directories
import config


def print_header(title: str):
    """Print formatted section header."""
    print(f"\n{'='*70}")
    print(f"{title.center(70)}")
    print(f"{'='*70}\n")


def evaluate_sumo_agent(env: SumoTrafficEnvironment, 
                        agent: DDQNAgent,
                        num_episodes: int = 10) -> dict:
    """
    Evaluate DDQN agent on SUMO environment.
    
    Args:
        env: SUMO traffic environment
        agent: Trained DDQN agent
        num_episodes: Number of evaluation episodes
        
    Returns:
        dict: Evaluation metrics
    """
    print(f"\nEvaluating DDQN Agent on SUMO ({num_episodes} episodes)...")
    
    rewards = []
    waiting_times = []
    avg_queues = []
    total_vehicles = []
    
    for episode in range(num_episodes):
        state = env.reset()
        episode_reward = 0.0
        done = False
        
        while not done:
            # Select action greedily (no exploration)
            action = agent.select_action(state, training=False)
            
            # Execute action
            next_state, reward, done, info = env.step(action)
            
            episode_reward += reward
            state = next_state
        
        # Collect metrics
        rewards.append(episode_reward)
        avg_queues.append(info['avg_queue'])
        waiting_time = env.get_total_waiting_time()
        waiting_times.append(waiting_time)
        total_vehicles.append(info['vehicles_served'])
        
        print(f"  Episode {episode+1}/{num_episodes}: "
              f"Reward={episode_reward:.2f}, "
              f"Avg Queue={info['avg_queue']:.2f}, "
              f"Waiting Time={waiting_time:.2f}s")
    
    metrics = {
        'avg_reward': np.mean(rewards),
        'std_reward': np.std(rewards),
        'avg_waiting_time': np.mean(waiting_times),
        'std_waiting_time': np.std(waiting_times),
        'avg_queue_length': np.mean(avg_queues),
        'std_queue_length': np.std(avg_queues),
        'avg_throughput': np.mean(total_vehicles)
    }
    
    print(f"\n  Average Reward: {metrics['avg_reward']:.2f} (±{metrics['std_reward']:.2f})")
    print(f"  Average Waiting Time: {metrics['avg_waiting_time']:.2f}s (±{metrics['std_waiting_time']:.2f})")
    print(f"  Average Queue Length: {metrics['avg_queue_length']:.2f} (±{metrics['std_queue_length']:.2f})")
    print(f"  Average Vehicles Served: {metrics['avg_throughput']:.1f}")
    
    return metrics


def evaluate_sumo_fixed_time(env: SumoTrafficEnvironment, num_episodes: int = 10) -> dict:
    """
    Evaluate fixed-time controller on SUMO.
    
    Args:
        env: SUMO traffic environment
        num_episodes: Number of evaluation episodes
        
    Returns:
        dict: Evaluation metrics
    """
    print(f"\nEvaluating Fixed-Time Controller on SUMO ({num_episodes} episodes)...")
    
    rewards = []
    waiting_times = []
    avg_queues = []
    total_vehicles = []
    
    phase_duration = 6  # 30 seconds / 5 seconds per timestep
    
    for episode in range(num_episodes):
        state = env.reset()
        episode_reward = 0.0
        done = False
        timestep_count = 0
        
        while not done:
            # Fixed-time schedule
            if timestep_count % (phase_duration * 2) < phase_duration:
                desired_phase = 0
            else:
                desired_phase = 1
            
            # Switch if needed
            if env.current_phase != desired_phase:
                action = 1
            else:
                action = 0
            
            # Execute action
            next_state, reward, done, info = env.step(action)
            
            episode_reward += reward
            timestep_count += 1
            state = next_state
        
        # Collect metrics
        rewards.append(episode_reward)
        avg_queues.append(info['avg_queue'])
        waiting_time = env.get_total_waiting_time()
        waiting_times.append(waiting_time)
        total_vehicles.append(info['vehicles_served'])
        
        print(f"  Episode {episode+1}/{num_episodes}: "
              f"Reward={episode_reward:.2f}, "
              f"Avg Queue={info['avg_queue']:.2f}, "
              f"Waiting Time={waiting_time:.2f}s")
    
    metrics = {
        'avg_reward': np.mean(rewards),
        'std_reward': np.std(rewards),
        'avg_waiting_time': np.mean(waiting_times),
        'std_waiting_time': np.std(waiting_times),
        'avg_queue_length': np.mean(avg_queues),
        'std_queue_length': np.std(avg_queues),
        'avg_throughput': np.mean(total_vehicles)
    }
    
    print(f"\n  Average Reward: {metrics['avg_reward']:.2f} (±{metrics['std_reward']:.2f})")
    print(f"  Average Waiting Time: {metrics['avg_waiting_time']:.2f}s (±{metrics['std_waiting_time']:.2f})")
    print(f"  Average Queue Length: {metrics['avg_queue_length']:.2f} (±{metrics['std_queue_length']:.2f})")
    print(f"  Average Vehicles Served: {metrics['avg_throughput']:.1f}")
    
    return metrics


def main():
    """
    Main function to run the Traffic DDQN project with SUMO.
    """
    parser = argparse.ArgumentParser(description='Traffic DDQN with SUMO')
    parser.add_argument('--gui', action='store_true', help='Use SUMO GUI (slower but visual)')
    parser.add_argument('--train', action='store_true', help='Train a new agent')
    parser.add_argument('--eval', action='store_true', help='Evaluate existing agent')
    parser.add_argument('--episodes', type=int, default=100, help='Number of training episodes')
    parser.add_argument('--eval-episodes', type=int, default=10, help='Number of evaluation episodes')
    parser.add_argument('--model', type=str, default='models/ddqn_traffic_sumo.pth', help='Model path')
    
    args = parser.parse_args()
    
    start_time = time.time()
    
    # Print project header
    print("\n" + "="*70)
    print("TRAFFIC MANAGEMENT SYSTEM USING DDQN + SUMO".center(70))
    print("Realistic Traffic Simulation with Reinforcement Learning".center(70))
    print("="*70 + "\n")
    
    # Check SUMO installation
    if 'SUMO_HOME' not in os.environ:
        print("ERROR: SUMO_HOME environment variable not set!")
        print("\nPlease install SUMO and set SUMO_HOME:")
        print("  Windows: set SUMO_HOME=C:\\Program Files (x86)\\Eclipse\\Sumo")
        print("  Linux: export SUMO_HOME=/usr/share/sumo")
        print("  Mac: export SUMO_HOME=/usr/local/opt/sumo/share/sumo")
        return
    
    print(f"✓ SUMO_HOME: {os.environ['SUMO_HOME']}")
    
    # Step 1: Setup
    print_header("STEP 1: INITIALIZATION")
    
    # Set random seeds
    set_seed(config.RANDOM_SEED)
    print(f"✓ Random seed set to {config.RANDOM_SEED}")
    
    # Create directories
    create_directories()
    
    # Create SUMO environment
    env = SumoTrafficEnvironment(use_gui=args.gui)
    print(f"✓ SUMO Environment created")
    print(f"  - GUI: {'Enabled' if args.gui else 'Disabled'}")
    print(f"  - Config: sumo_files/intersection.sumocfg")
    print(f"  - State dimension: {config.STATE_DIM}")
    print(f"  - Action dimension: {config.ACTION_DIM}")
    
    # Create agent
    agent = DDQNAgent(state_dim=config.STATE_DIM, action_dim=config.ACTION_DIM)
    print(f"✓ DDQN Agent created")
    
    # Training mode
    if args.train:
        print_header("STEP 2: TRAINING DDQN AGENT ON SUMO")
        
        print(f"Training for {args.episodes} episodes...")
        print(f"Note: SUMO simulation may take longer than simple environment.\n")
        
        rewards_history = train_ddqn(
            env=env,
            agent=agent,
            num_episodes=args.episodes,
            target_update_freq=config.TARGET_UPDATE_FREQ,
            checkpoint_freq=max(args.episodes // 10, 10),
            log_freq=max(args.episodes // 20, 5)
        )
        
        # Save final model
        agent.save(args.model)
        print(f"✓ Model saved to {args.model}")
        
        # Plot training curves
        plot_training_curves(rewards_history, save_path='results/training_curves_sumo.png')
        
        # Close environment
        env.close()
    
    # Evaluation mode
    if args.eval:
        print_header("STEP 3: EVALUATING ON SUMO")
        
        # Load model if not training
        if not args.train and os.path.exists(args.model):
            agent.load(args.model)
            print(f"✓ Loaded model from {args.model}")
        elif not args.train:
            print(f"ERROR: Model not found at {args.model}")
            print("Please train a model first with --train flag")
            return
        
        # Evaluate DDQN agent
        ddqn_metrics = evaluate_sumo_agent(env, agent, num_episodes=args.eval_episodes)
        
        # Evaluate baseline
        print_header("STEP 4: BASELINE COMPARISON")
        baseline_metrics = {'fixed': evaluate_sumo_fixed_time(env, num_episodes=args.eval_episodes)}
        
        # Calculate improvement
        improvement = ((baseline_metrics['fixed']['avg_waiting_time'] - 
                       ddqn_metrics['avg_waiting_time']) / 
                       baseline_metrics['fixed']['avg_waiting_time']) * 100
        
        print_header("RESULTS SUMMARY")
        print(f"\n{'Method':<15} {'Avg Wait Time':<15} {'Avg Queue':<15}")
        print("-" * 45)
        print(f"{'DDQN':<15} {ddqn_metrics['avg_waiting_time']:>10.2f}s    {ddqn_metrics['avg_queue_length']:>10.2f}")
        print(f"{'Fixed-Time':<15} {baseline_metrics['fixed']['avg_waiting_time']:>10.2f}s    {baseline_metrics['fixed']['avg_queue_length']:>10.2f}")
        
        print(f"\n✓ DDQN improved waiting time by {improvement:.1f}% over fixed-time control")
        
        # Close environment
        env.close()
    
    # Summary
    end_time = time.time()
    elapsed_time = end_time - start_time
    
    print("\n" + "="*70)
    print("SUMO SIMULATION COMPLETED!".center(70))
    print("="*70)
    print(f"\nTotal execution time: {elapsed_time/60:.2f} minutes")
    print("\n" + "="*70 + "\n")


if __name__ == "__main__":
    main()
