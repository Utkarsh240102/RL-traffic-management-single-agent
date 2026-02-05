"""
Main entry point for Traffic DDQN Project.

This script orchestrates the complete workflow:
1. Environment and agent initialization
2. Training the DDQN agent
3. Evaluation and comparison with baselines
4. Visualization and results generation
"""

import numpy as np
import torch
import os
import time

from environment import TrafficEnvironment
from agent import DDQNAgent
from train import train_ddqn, quick_test
from evaluate import (evaluate_agent, evaluate_fixed_time, evaluate_random, 
                      evaluate_greedy, plot_training_curves, plot_comparison, 
                      plot_queue_dynamics)
from utils import set_seed, create_directories, save_metrics_to_csv
import config


def print_header(title: str):
    """Print formatted section header."""
    print(f"\n{'='*70}")
    print(f"{title.center(70)}")
    print(f"{'='*70}\n")


def calculate_improvement(ddqn_value: float, baseline_value: float) -> float:
    """
    Calculate percentage improvement.
    
    Args:
        ddqn_value (float): DDQN metric value
        baseline_value (float): Baseline metric value
        
    Returns:
        float: Improvement percentage
    """
    if baseline_value == 0:
        return 0.0
    return ((baseline_value - ddqn_value) / baseline_value) * 100


def main():
    """
    Main function to run the complete Traffic DDQN project.
    """
    start_time = time.time()
    
    # Print project header
    print("\n" + "="*70)
    print("TRAFFIC MANAGEMENT SYSTEM USING DDQN".center(70))
    print("4-Way Intersection Control with Reinforcement Learning".center(70))
    print("="*70 + "\n")
    
    # Step 1: Setup
    print_header("STEP 1: INITIALIZATION")
    
    # Set random seeds for reproducibility
    set_seed(config.RANDOM_SEED)
    print(f"✓ Random seed set to {config.RANDOM_SEED}")
    
    # Create necessary directories
    create_directories()
    
    # Create environment
    env = TrafficEnvironment()
    print(f"✓ Environment created")
    print(f"  - State dimension: {config.STATE_DIM}")
    print(f"  - Action dimension: {config.ACTION_DIM}")
    print(f"  - Max episode steps: {config.MAX_EPISODE_STEPS}")
    print(f"  - Arrival rates: {config.ARRIVAL_RATES}")
    
    # Create agent
    agent = DDQNAgent(state_dim=config.STATE_DIM, action_dim=config.ACTION_DIM)
    print(f"✓ DDQN Agent created")
    print(f"  - Learning rate: {config.LEARNING_RATE}")
    print(f"  - Gamma: {config.GAMMA}")
    print(f"  - Epsilon: {config.EPSILON_START} → {config.EPSILON_MIN}")
    print(f"  - Batch size: {config.BATCH_SIZE}")
    print(f"  - Replay buffer size: {config.REPLAY_BUFFER_SIZE}")
    
    # Step 2: Training
    print_header("STEP 2: TRAINING DDQN AGENT")
    
    print(f"Training for {config.NUM_EPISODES} episodes...")
    print(f"This may take some time. Please be patient.\n")
    
    rewards_history = train_ddqn(
        env=env,
        agent=agent,
        num_episodes=config.NUM_EPISODES,
        target_update_freq=config.TARGET_UPDATE_FREQ,
        checkpoint_freq=config.CHECKPOINT_FREQ,
        log_freq=config.LOG_FREQ
    )
    
    # Save final model
    final_model_path = 'models/ddqn_traffic_final.pth'
    agent.save(final_model_path)
    print(f"✓ Final model saved to {final_model_path}")
    
    # Plot training curves
    plot_training_curves(rewards_history)
    
    # Step 3: Evaluation
    print_header("STEP 3: EVALUATING TRAINED AGENT")
    
    ddqn_metrics = evaluate_agent(env, agent, num_episodes=config.EVAL_EPISODES)
    
    # Quick visualization of one episode
    print("\nGenerating queue dynamics visualization...")
    plot_queue_dynamics(env, agent)
    
    # Step 4: Baseline Comparisons
    print_header("STEP 4: BASELINE COMPARISONS")
    
    baseline_metrics = {}
    
    # Fixed-Time Controller
    baseline_metrics['fixed'] = evaluate_fixed_time(env, num_episodes=config.EVAL_EPISODES)
    
    # Random Policy
    baseline_metrics['random'] = evaluate_random(env, num_episodes=config.EVAL_EPISODES)
    
    # Greedy Policy
    baseline_metrics['greedy'] = evaluate_greedy(env, num_episodes=config.EVAL_EPISODES)
    
    # Step 5: Comparison Visualization
    print_header("STEP 5: GENERATING COMPARISON PLOTS")
    
    plot_comparison(ddqn_metrics, baseline_metrics)
    
    # Step 6: Results Summary
    print_header("STEP 6: RESULTS SUMMARY")
    
    print("PERFORMANCE METRICS:")
    print(f"\n{'Method':<15} {'Avg Wait Time':<15} {'Avg Queue':<15} {'Throughput':<15}")
    print("-" * 60)
    print(f"{'DDQN':<15} {ddqn_metrics['avg_waiting_time']:>10.2f}s    {ddqn_metrics['avg_queue_length']:>10.2f}    {ddqn_metrics['avg_throughput']:>10.1f}")
    print(f"{'Fixed-Time':<15} {baseline_metrics['fixed']['avg_waiting_time']:>10.2f}s    {baseline_metrics['fixed']['avg_queue_length']:>10.2f}    {baseline_metrics['fixed']['avg_throughput']:>10.1f}")
    print(f"{'Random':<15} {baseline_metrics['random']['avg_waiting_time']:>10.2f}s    {baseline_metrics['random']['avg_queue_length']:>10.2f}    {baseline_metrics['random']['avg_throughput']:>10.1f}")
    print(f"{'Greedy':<15} {baseline_metrics['greedy']['avg_waiting_time']:>10.2f}s    {baseline_metrics['greedy']['avg_queue_length']:>10.2f}    {baseline_metrics['greedy']['avg_throughput']:>10.1f}")
    
    # Calculate improvements
    print("\n" + "="*70)
    print("IMPROVEMENT OVER BASELINES:")
    print("="*70)
    
    for baseline_name, baseline_data in baseline_metrics.items():
        wait_improvement = calculate_improvement(
            ddqn_metrics['avg_waiting_time'],
            baseline_data['avg_waiting_time']
        )
        queue_improvement = calculate_improvement(
            ddqn_metrics['avg_queue_length'],
            baseline_data['avg_queue_length']
        )
        
        print(f"\nDDQN vs {baseline_name.upper()}:")
        print(f"  Waiting Time Reduction: {wait_improvement:>6.1f}%")
        print(f"  Queue Length Reduction: {queue_improvement:>6.1f}%")
    
    # Save all metrics to CSV
    print("\n" + "="*70)
    print("SAVING RESULTS:")
    print("="*70)
    
    all_metrics = {
        'method': ['DDQN', 'Fixed-Time', 'Random', 'Greedy'],
        'avg_waiting_time': [
            ddqn_metrics['avg_waiting_time'],
            baseline_metrics['fixed']['avg_waiting_time'],
            baseline_metrics['random']['avg_waiting_time'],
            baseline_metrics['greedy']['avg_waiting_time']
        ],
        'std_waiting_time': [
            ddqn_metrics['std_waiting_time'],
            baseline_metrics['fixed']['std_waiting_time'],
            baseline_metrics['random']['std_waiting_time'],
            baseline_metrics['greedy']['std_waiting_time']
        ],
        'avg_queue_length': [
            ddqn_metrics['avg_queue_length'],
            baseline_metrics['fixed']['avg_queue_length'],
            baseline_metrics['random']['avg_queue_length'],
            baseline_metrics['greedy']['avg_queue_length']
        ],
        'avg_throughput': [
            ddqn_metrics['avg_throughput'],
            baseline_metrics['fixed']['avg_throughput'],
            baseline_metrics['random']['avg_throughput'],
            baseline_metrics['greedy']['avg_throughput']
        ]
    }
    
    import pandas as pd
    df = pd.DataFrame(all_metrics)
    csv_path = 'results/evaluation_metrics.csv'
    df.to_csv(csv_path, index=False)
    print(f"✓ Evaluation metrics saved to {csv_path}")
    
    # Final summary
    end_time = time.time()
    elapsed_time = end_time - start_time
    
    print("\n" + "="*70)
    print("PROJECT COMPLETED SUCCESSFULLY!".center(70))
    print("="*70)
    print(f"\nTotal execution time: {elapsed_time/60:.2f} minutes")
    print(f"\nGenerated files:")
    print(f"  - Model: {final_model_path}")
    print(f"  - Training curves: results/training_curves.png")
    print(f"  - Comparison plot: results/comparison.png")
    print(f"  - Queue dynamics: results/queue_dynamics.png")
    print(f"  - Metrics CSV: results/evaluation_metrics.csv")
    print(f"  - Training log: logs/training_log.csv")
    print(f"\nKey Result:")
    best_baseline = min(baseline_metrics.items(), 
                       key=lambda x: x[1]['avg_waiting_time'])
    best_improvement = calculate_improvement(
        ddqn_metrics['avg_waiting_time'],
        best_baseline[1]['avg_waiting_time']
    )
    print(f"  DDQN reduced average waiting time by {best_improvement:.1f}% compared to {best_baseline[0]} policy")
    print("\n" + "="*70 + "\n")


if __name__ == "__main__":
    main()
