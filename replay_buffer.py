"""
Experience Replay Buffer for DDQN.
"""

import numpy as np
import torch
from collections import deque
import random
from typing import Tuple


class ReplayBuffer:
    """
    Fixed-size buffer to store experience tuples for experience replay.
    
    Attributes:
        capacity (int): Maximum size of buffer
        buffer (deque): Double-ended queue storing experiences
        device (torch.device): Device to load tensors onto (CPU or CUDA)
    """
    
    def __init__(self, capacity: int = 10000, device: torch.device = None):
        """
        Initialize a ReplayBuffer object.
        
        Args:
            capacity (int): Maximum number of experiences to store
            device (torch.device): Device for tensor operations
        """
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)
        self.device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    def store(self, state: np.ndarray, action: int, reward: float, 
              next_state: np.ndarray, done: bool):
        """
        Add a new experience to the buffer.
        
        Args:
            state (np.ndarray): Current state
            action (int): Action taken
            reward (float): Reward received
            next_state (np.ndarray): Next state
            done (bool): Whether episode terminated
        """
        experience = (state, action, reward, next_state, done)
        self.buffer.append(experience)
    
    def sample(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, 
                                                torch.Tensor, torch.Tensor]:
        """
        Randomly sample a batch of experiences from the buffer.
        
        Args:
            batch_size (int): Number of experiences to sample
            
        Returns:
            Tuple of PyTorch tensors: (states, actions, rewards, next_states, dones)
        """
        # Ensure we don't sample more than available
        batch_size = min(batch_size, len(self.buffer))
        
        # Randomly sample experiences
        experiences = random.sample(self.buffer, batch_size)
        
        # Unzip the experiences
        states, actions, rewards, next_states, dones = zip(*experiences)
        
        # Convert to numpy arrays
        states = np.array(states, dtype=np.float32)
        actions = np.array(actions, dtype=np.int64)
        rewards = np.array(rewards, dtype=np.float32)
        next_states = np.array(next_states, dtype=np.float32)
        dones = np.array(dones, dtype=np.float32)
        
        # Convert to PyTorch tensors and move to device
        states_tensor = torch.from_numpy(states).to(self.device)
        actions_tensor = torch.from_numpy(actions).unsqueeze(1).to(self.device)
        rewards_tensor = torch.from_numpy(rewards).unsqueeze(1).to(self.device)
        next_states_tensor = torch.from_numpy(next_states).to(self.device)
        dones_tensor = torch.from_numpy(dones).unsqueeze(1).to(self.device)
        
        return states_tensor, actions_tensor, rewards_tensor, next_states_tensor, dones_tensor
    
    def __len__(self) -> int:
        """
        Return the current size of the buffer.
        
        Returns:
            int: Number of experiences in buffer
        """
        return len(self.buffer)
    
    def clear(self):
        """
        Clear all experiences from the buffer.
        """
        self.buffer.clear()
    
    def is_ready(self, batch_size: int) -> bool:
        """
        Check if buffer has enough experiences to sample a batch.
        
        Args:
            batch_size (int): Required batch size
            
        Returns:
            bool: True if buffer size >= batch_size
        """
        return len(self.buffer) >= batch_size
