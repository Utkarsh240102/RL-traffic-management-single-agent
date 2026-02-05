"""
DDQN Agent for Traffic Light Control.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Tuple
import os

from network import DDQNNetwork
from replay_buffer import ReplayBuffer
import config


class DDQNAgent:
    """
    Double Deep Q-Network (DDQN) agent for traffic control.
    
    Implements the DDQN algorithm with:
    - Online network for action selection and training
    - Target network for stable Q-value targets
    - Experience replay buffer
    - Epsilon-greedy exploration
    """
    
    def __init__(self,
                 state_dim: int = None,
                 action_dim: int = None,
                 learning_rate: float = None,
                 gamma: float = None,
                 epsilon_start: float = None,
                 epsilon_decay: float = None,
                 epsilon_min: float = None,
                 batch_size: int = None,
                 buffer_size: int = None):
        """
        Initialize the DDQN agent.
        
        Args:
            state_dim (int): Dimension of state space
            action_dim (int): Dimension of action space
            learning_rate (float): Learning rate for optimizer
            gamma (float): Discount factor
            epsilon_start (float): Initial exploration rate
            epsilon_decay (float): Epsilon decay rate
            epsilon_min (float): Minimum epsilon value
            batch_size (int): Batch size for training
            buffer_size (int): Replay buffer capacity
        """
        # Use config values if not provided
        self.state_dim = state_dim if state_dim else config.STATE_DIM
        self.action_dim = action_dim if action_dim else config.ACTION_DIM
        self.learning_rate = learning_rate if learning_rate else config.LEARNING_RATE
        self.gamma = gamma if gamma else config.GAMMA
        self.epsilon = epsilon_start if epsilon_start else config.EPSILON_START
        self.epsilon_decay = epsilon_decay if epsilon_decay else config.EPSILON_DECAY
        self.epsilon_min = epsilon_min if epsilon_min else config.EPSILON_MIN
        self.batch_size = batch_size if batch_size else config.BATCH_SIZE
        
        # Device configuration - Auto-detect GPU
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
            print(f"✓ Using device: {self.device} - {torch.cuda.get_device_name(0)}")
            print(f"  GPU Memory Available: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        else:
            self.device = torch.device("cpu")
            print(f"Using device: {self.device}")
            print(f"  Note: For GPU acceleration, install CUDA-enabled PyTorch:")
            print(f"        pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118")
        
        # Initialize networks
        self.online_network = DDQNNetwork(self.state_dim, self.action_dim).to(self.device)
        self.target_network = DDQNNetwork(self.state_dim, self.action_dim).to(self.device)
        
        # Initialize target network with same weights as online network
        self.update_target_network()
        
        # Optimizer
        self.optimizer = optim.Adam(self.online_network.parameters(), lr=self.learning_rate)
        
        # Loss function
        self.criterion = nn.MSELoss()
        
        # Replay buffer
        buffer_size = buffer_size if buffer_size else config.REPLAY_BUFFER_SIZE
        self.replay_buffer = ReplayBuffer(capacity=buffer_size, device=self.device)
        
        # Training statistics
        self.training_step = 0
        self.total_loss = 0.0
    
    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        """
        Select action using epsilon-greedy policy.
        
        Args:
            state (np.ndarray): Current state
            training (bool): Whether in training mode (uses exploration)
            
        Returns:
            int: Selected action (0 or 1)
        """
        # Epsilon-greedy exploration during training
        if training and np.random.random() < self.epsilon:
            return np.random.randint(0, self.action_dim)
        
        # Greedy action selection
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.online_network(state_tensor)
            action = q_values.argmax(dim=1).item()
        
        return action
    
    def train(self) -> float:
        """
        Train the agent using a batch from replay buffer.
        
        Implements DDQN algorithm:
        1. Sample batch from replay buffer
        2. Calculate current Q-values from online network
        3. Calculate target Q-values using DDQN formula:
           - Online network selects best next action
           - Target network evaluates selected action
        4. Compute loss and update online network
        
        Returns:
            float: Training loss value
        """
        # Check if buffer has enough samples
        if not self.replay_buffer.is_ready(self.batch_size):
            return 0.0
        
        # Sample batch from replay buffer
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)
        
        # Calculate current Q-values from online network
        current_q_values = self.online_network(states).gather(1, actions)
        
        # DDQN Target Calculation
        with torch.no_grad():
            # Step 1: Online network selects best next action
            next_actions = self.online_network(next_states).argmax(dim=1, keepdim=True)
            
            # Step 2: Target network evaluates the selected action
            next_q_values = self.target_network(next_states).gather(1, next_actions)
            
            # Step 3: Calculate TD target
            # target = reward + (1 - done) * gamma * next_q_value
            target_q_values = rewards + (1 - dones) * self.gamma * next_q_values
        
        # Compute loss
        loss = self.criterion(current_q_values, target_q_values)
        
        # Optimize the online network
        self.optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(self.online_network.parameters(), max_norm=10.0)
        
        self.optimizer.step()
        
        # Update statistics
        self.training_step += 1
        self.total_loss += loss.item()
        
        return loss.item()
    
    def update_target_network(self):
        """
        Copy weights from online network to target network.
        
        This should be called periodically (e.g., every 10 episodes)
        to provide stable Q-value targets during training.
        """
        self.target_network.load_state_dict(self.online_network.state_dict())
    
    def decay_epsilon(self):
        """
        Decay epsilon value for exploration.
        
        Multiplies epsilon by decay rate and ensures it doesn't go below minimum.
        """
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
    
    def store_experience(self, state: np.ndarray, action: int, reward: float,
                        next_state: np.ndarray, done: bool):
        """
        Store experience in replay buffer.
        
        Args:
            state (np.ndarray): Current state
            action (int): Action taken
            reward (float): Reward received
            next_state (np.ndarray): Next state
            done (bool): Whether episode terminated
        """
        self.replay_buffer.store(state, action, reward, next_state, done)
    
    def save(self, filepath: str):
        """
        Save agent's networks and optimizer state.
        
        Args:
            filepath (str): Path to save checkpoint
        """
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        checkpoint = {
            'online_network_state_dict': self.online_network.state_dict(),
            'target_network_state_dict': self.target_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'training_step': self.training_step,
            'total_loss': self.total_loss
        }
        
        torch.save(checkpoint, filepath)
        print(f"✓ Model saved to {filepath}")
    
    def load(self, filepath: str):
        """
        Load agent's networks and optimizer state.
        
        Args:
            filepath (str): Path to load checkpoint from
        """
        if not os.path.exists(filepath):
            print(f"Warning: Checkpoint file {filepath} not found!")
            return
        
        checkpoint = torch.load(filepath, map_location=self.device)
        
        self.online_network.load_state_dict(checkpoint['online_network_state_dict'])
        self.target_network.load_state_dict(checkpoint['target_network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epsilon = checkpoint.get('epsilon', self.epsilon)
        self.training_step = checkpoint.get('training_step', 0)
        self.total_loss = checkpoint.get('total_loss', 0.0)
        
        print(f"✓ Model loaded from {filepath}")
    
    def get_average_loss(self) -> float:
        """
        Get average training loss.
        
        Returns:
            float: Average loss per training step
        """
        if self.training_step == 0:
            return 0.0
        return self.total_loss / self.training_step
    
    def reset_statistics(self):
        """
        Reset training statistics.
        """
        self.training_step = 0
        self.total_loss = 0.0
