"""
Training script for DDQN Traffic Controller.
"""

import numpy as np
import pandas as pd
from typing import List, Dict
import os

from environment import TrafficEnvironment
from agent import DDQNAgent
import config
from utils import print_training_progress, save_training_log


def train_ddqn(env: TrafficEnvironment, 
               agent: DDQNAgent,
               num_episodes: int = None,
               target_update_freq: int = None,
               checkpoint_freq: int = None,
               log_freq: int = None) -> List[float]:
    """
    Train the DDQN agent on the traffic environment.
    
    Args:
        env (TrafficEnvironment): Traffic environment
        agent (DDQNAgent): DDQN agent to train
        num_episodes (int): Number of training episodes
        target_update_freq (int): Frequency to update target network (episodes)
        checkpoint_freq (int): Frequency to save checkpoints (episodes)
        log_freq (int): Frequency to print progress (episodes)
        
    Returns:
        list: Episode rewards history
    """
    # Use config values if not provided
    num_episodes = num_episodes if num_episodes else config.NUM_EPISODES
    target_update_freq = target_update_freq if target_update_freq else config.TARGET_UPDATE_FREQ
    checkpoint_freq = checkpoint_freq if checkpoint_freq else config.CHECKPOINT_FREQ
    log_freq = log_freq if log_freq else config.LOG_FREQ
    
    # Training metrics
    rewards_history = []
    avg_queue_history = []
    waiting_time_history = []
    loss_history = []
    epsilon_history = []
    
    # Detailed training log
    training_log = []
    
    print("=" * 70)
    print("STARTING DDQN TRAINING")
    print("=" * 70)
    print(f"Episodes: {num_episodes}")
    print(f"Target Update Frequency: {target_update_freq} episodes")
    print(f"Checkpoint Frequency: {checkpoint_freq} episodes")
    print(f"Initial Epsilon: {agent.epsilon:.3f}")
    print(f"Batch Size: {agent.batch_size}")
    print(f"Replay Buffer Size: {len(agent.replay_buffer)}/{agent.replay_buffer.capacity}")
    print("=" * 70)
    
    for episode in range(1, num_episodes + 1):
        # Reset environment
        state = env.reset()
        episode_reward = 0.0
        episode_loss = 0.0
        loss_count = 0
        done = False
        step_count = 0
        
        # Episode loop
        while not done:
            # Select action using epsilon-greedy policy
            action = agent.select_action(state, training=True)
            
            # Execute action in environment
            next_state, reward, done, info = env.step(action)
            
            # Store experience in replay buffer
            agent.store_experience(state, action, reward, next_state, done)
            
            # Train agent if buffer has enough samples
            if agent.replay_buffer.is_ready(agent.batch_size):
                loss = agent.train()
                episode_loss += loss
                loss_count += 1
            
            # Accumulate reward
            episode_reward += reward
            step_count += 1
            
            # Print progress every 100 steps within episode
            if step_count % 100 == 0:
                print(f"  Episode {episode} - Step {step_count}: Reward so far = {episode_reward:.2f}, Avg Queue = {info.get('avg_queue', 0):.2f}")
            
            # Update state
            state = next_state
        
        # Episode finished
        rewards_history.append(episode_reward)
        avg_queue = info['avg_queue']
        avg_queue_history.append(avg_queue)
        waiting_time_history.append(env.get_total_waiting_time())
        
        # Calculate average loss for episode
        avg_episode_loss = episode_loss / max(1, loss_count)
        loss_history.append(avg_episode_loss)
        epsilon_history.append(agent.epsilon)
        
        # Print episode summary immediately
        window = min(10, len(rewards_history))
        recent_avg = np.mean(rewards_history[-window:])
        print(f"\n{'='*70}")
        print(f"Episode {episode}/{num_episodes} COMPLETE")
        print(f"  Episode Reward: {episode_reward:.2f}")
        print(f"  Recent Avg (last {window}): {recent_avg:.2f}")
        print(f"  Avg Queue Length: {avg_queue:.2f}")
        print(f"  Total Waiting Time: {env.get_total_waiting_time():.2f}s")
        print(f"  Epsilon: {agent.epsilon:.4f}")
        print(f"  Avg Loss: {avg_episode_loss:.4f}")
        print(f"  Vehicles Served: {info.get('vehicles_served', 0)}")
        print(f"{'='*70}\n")
        
        # Update target network
        if episode % target_update_freq == 0:
            agent.update_target_network()
            print(f"  → Target network updated at episode {episode}")
        
        # Decay epsilon
        agent.decay_epsilon()
        
        # Log progress
        if episode % log_freq == 0:
            # Calculate moving average reward (last 50 episodes)
            window = min(50, len(rewards_history))
            moving_avg_reward = np.mean(rewards_history[-window:])
            moving_avg_queue = np.mean(avg_queue_history[-window:])
            
            print_training_progress(
                episode=episode,
                total_episodes=num_episodes,
                episode_reward=episode_reward,
                avg_reward=moving_avg_reward,
                epsilon=agent.epsilon,
                avg_queue=avg_queue
            )
            
            print(f"         Loss: {avg_episode_loss:.4f} | "
                  f"Buffer: {len(agent.replay_buffer)}/{agent.replay_buffer.capacity} | "
                  f"Vehicles Served: {info['vehicles_served']}")
        
        # Save checkpoint
        if episode % checkpoint_freq == 0:
            checkpoint_path = f"checkpoints/episode_{episode}.pth"
            agent.save(checkpoint_path)
        
        # Store detailed log
        training_log.append({
            'episode': episode,
            'reward': episode_reward,
            'avg_queue': avg_queue,
            'waiting_time': env.get_total_waiting_time(),
            'loss': avg_episode_loss,
            'epsilon': agent.epsilon,
            'vehicles_served': info['vehicles_served'],
            'vehicles_lost': info['vehicles_lost']
        })
    
    # Training complete
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)
    
    # Calculate final statistics
    window = min(100, len(rewards_history))
    final_avg_reward = np.mean(rewards_history[-window:])
    final_avg_queue = np.mean(avg_queue_history[-window:])
    
    print(f"Final Average Reward (last {window} episodes): {final_avg_reward:.2f}")
    print(f"Final Average Queue Length (last {window} episodes): {final_avg_queue:.2f}")
    print(f"Final Epsilon: {agent.epsilon:.3f}")
    print(f"Total Training Steps: {agent.training_step}")
    print("=" * 70 + "\n")
    
    # Save training log
    save_training_log(training_log, 'logs/training_log.csv')
    
    return rewards_history


def evaluate_episode(env: TrafficEnvironment, 
                     agent: DDQNAgent,
                     render: bool = False) -> Dict:
    """
    Evaluate agent for one episode without exploration.
    
    Args:
        env (TrafficEnvironment): Traffic environment
        agent (DDQNAgent): Trained agent
        render (bool): Whether to render episode
        
    Returns:
        dict: Episode metrics
    """
    state = env.reset()
    episode_reward = 0.0
    done = False
    
    queue_history = []
    
    while not done:
        # Select action greedily (no exploration)
        action = agent.select_action(state, training=False)
        
        # Execute action
        next_state, reward, done, info = env.step(action)
        
        episode_reward += reward
        queue_history.append([len(q) for q in env.queues])
        
        if render:
            env.render()
        
        state = next_state
    
    metrics = {
        'reward': episode_reward,
        'avg_queue': info['avg_queue'],
        'total_waiting_time': env.get_total_waiting_time(),
        'vehicles_served': info['vehicles_served'],
        'vehicles_lost': info['vehicles_lost'],
        'avg_waiting_time_per_vehicle': env.get_total_waiting_time() / max(1, info['vehicles_served']),
        'queue_history': queue_history
    }
    
    return metrics


def quick_test(env: TrafficEnvironment, agent: DDQNAgent, num_episodes: int = 10):
    """
    Quick test of trained agent.
    
    Args:
        env (TrafficEnvironment): Traffic environment
        agent (DDQNAgent): Trained agent
        num_episodes (int): Number of test episodes
    """
    print(f"\nRunning quick test ({num_episodes} episodes)...")
    
    results = []
    for i in range(num_episodes):
        metrics = evaluate_episode(env, agent, render=False)
        results.append(metrics)
    
    # Aggregate results
    avg_reward = np.mean([r['reward'] for r in results])
    avg_queue = np.mean([r['avg_queue'] for r in results])
    avg_waiting_time = np.mean([r['avg_waiting_time_per_vehicle'] for r in results])
    
    print(f"\nQuick Test Results:")
    print(f"  Average Reward: {avg_reward:.2f}")
    print(f"  Average Queue Length: {avg_queue:.2f}")
    print(f"  Average Waiting Time per Vehicle: {avg_waiting_time:.2f}s")
