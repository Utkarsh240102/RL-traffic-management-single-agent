"""
Neural Network Architecture for DDQN Traffic Controller.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DDQNNetwork(nn.Module):
    """
    Deep Q-Network for traffic light control.
    
    Architecture:
        Input Layer: 6 neurons (state dimension)
        Hidden Layer 1: 128 neurons, ReLU activation
        Hidden Layer 2: 128 neurons, ReLU activation
        Output Layer: 2 neurons (Q-values for each action, no activation)
    """
    
    def __init__(self, state_dim: int = 6, action_dim: int = 2, hidden_dim: int = 128):
        """
        Initialize the DDQN network.
        
        Args:
            state_dim (int): Dimension of state space
            action_dim (int): Dimension of action space
            hidden_dim (int): Number of neurons in hidden layers
        """
        super(DDQNNetwork, self).__init__()
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        
        # Define network layers
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)
        
        # Initialize weights using Xavier/He initialization
        self._initialize_weights()
    
    def _initialize_weights(self):
        """
        Initialize network weights using He initialization for ReLU activations.
        """
        nn.init.kaiming_uniform_(self.fc1.weight, nonlinearity='relu')
        nn.init.kaiming_uniform_(self.fc2.weight, nonlinearity='relu')
        nn.init.kaiming_uniform_(self.fc3.weight, nonlinearity='linear')
        
        # Initialize biases to zero
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.bias)
        nn.init.zeros_(self.fc3.bias)
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.
        
        Args:
            state (torch.Tensor): Input state tensor of shape (batch_size, state_dim)
            
        Returns:
            torch.Tensor: Q-values tensor of shape (batch_size, action_dim)
        """
        # First hidden layer with ReLU activation
        x = F.relu(self.fc1(state))
        
        # Second hidden layer with ReLU activation
        x = F.relu(self.fc2(x))
        
        # Output layer (no activation)
        q_values = self.fc3(x)
        
        return q_values
    
    def get_action(self, state: torch.Tensor) -> int:
        """
        Get the best action for a given state (greedy policy).
        
        Args:
            state (torch.Tensor): Input state tensor
            
        Returns:
            int: Action index with highest Q-value
        """
        with torch.no_grad():
            q_values = self.forward(state)
            action = q_values.argmax(dim=1).item()
        return action
