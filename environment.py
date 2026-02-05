"""
Traffic Environment for 4-way intersection simulation.
"""

import numpy as np
from typing import Tuple, Dict, List
import config


class TrafficEnvironment:
    """
    Traffic intersection environment for reinforcement learning.
    
    State Space (6 dimensions):
        - queue_length_north (0-20)
        - queue_length_south (0-20)
        - queue_length_east (0-20)
        - queue_length_west (0-20)
        - current_phase (0 = North-South, 1 = East-West)
        - time_since_last_change (0-60 seconds)
    
    Action Space (2 discrete actions):
        - 0: Keep current phase
        - 1: Switch to next phase
    """
    
    def __init__(self, 
                 arrival_rates: List[float] = None,
                 service_rate: float = None,
                 max_queue_length: int = None,
                 timestep_duration: int = None,
                 max_episode_steps: int = None):
        """
        Initialize the traffic environment.
        
        Args:
            arrival_rates (list): Poisson arrival rates for [N, S, E, W]
            service_rate (float): Service rate when light is green
            max_queue_length (int): Maximum vehicles per queue
            timestep_duration (int): Duration of each timestep in seconds
            max_episode_steps (int): Maximum steps per episode
        """
        # Use config values if not provided
        self.arrival_rates = arrival_rates if arrival_rates else config.ARRIVAL_RATES
        self.service_rate = service_rate if service_rate else config.SERVICE_RATE
        self.max_queue_length = max_queue_length if max_queue_length else config.MAX_QUEUE_LENGTH
        self.timestep_duration = timestep_duration if timestep_duration else config.TIMESTEP_DURATION
        self.max_episode_steps = max_episode_steps if max_episode_steps else config.MAX_EPISODE_STEPS
        
        # State variables
        self.queues = [[], [], [], []]  # List of vehicle arrival times for [N, S, E, W]
        self.current_phase = 0  # 0 = North-South green, 1 = East-West green
        self.time_since_last_change = 0  # Time in seconds
        self.current_timestep = 0
        self.total_waiting_time = 0.0
        self.simulation_time = 0  # Total simulation time in seconds
        
        # Direction names for readability
        self.direction_names = ['North', 'South', 'East', 'West']
        
        # Track statistics
        self.total_vehicles_served = 0
        self.total_vehicles_lost = 0  # Vehicles that couldn't enter due to full queue
    
    def reset(self) -> np.ndarray:
        """
        Reset the environment to initial state.
        
        Returns:
            np.ndarray: Initial state
        """
        self.queues = [[], [], [], []]
        self.current_phase = 0
        self.time_since_last_change = 0
        self.current_timestep = 0
        self.total_waiting_time = 0.0
        self.simulation_time = 0
        self.total_vehicles_served = 0
        self.total_vehicles_lost = 0
        
        return self._get_state()
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        Execute one timestep within the environment.
        
        Args:
            action (int): 0 = keep phase, 1 = switch phase
            
        Returns:
            tuple: (next_state, reward, done, info)
        """
        # Store previous state for reward calculation
        prev_total_queue = sum(len(q) for q in self.queues)
        
        # Validate action
        switched_too_quickly = False
        if action == 1:  # Switch phase
            # Enforce minimum time between switches (1 timestep = 5 seconds)
            if self.time_since_last_change >= self.timestep_duration:
                self.current_phase = 1 - self.current_phase  # Toggle between 0 and 1
                self.time_since_last_change = 0
            else:
                switched_too_quickly = True
                # Don't actually switch, but penalize
        
        # Process departures (vehicles leaving when light is green)
        self._process_departures()
        
        # Generate new arrivals
        self._generate_arrivals()
        
        # Update time
        self.time_since_last_change += self.timestep_duration
        self.simulation_time += self.timestep_duration
        self.current_timestep += 1
        
        # Calculate reward
        reward = self._calculate_reward(switched_too_quickly)
        
        # Get next state
        next_state = self._get_state()
        
        # Check if episode is done
        done = self._is_done()
        
        # Additional info
        info = {
            'total_queue': sum(len(q) for q in self.queues),
            'avg_queue': sum(len(q) for q in self.queues) / 4.0,
            'current_phase': self.current_phase,
            'timestep': self.current_timestep,
            'vehicles_served': self.total_vehicles_served,
            'vehicles_lost': self.total_vehicles_lost
        }
        
        return next_state, reward, done, info
    
    def _generate_arrivals(self):
        """
        Generate new vehicle arrivals using Poisson process.
        """
        for i, rate in enumerate(self.arrival_rates):
            # Expected arrivals = rate * timestep_duration
            expected_arrivals = rate * self.timestep_duration
            num_arrivals = np.random.poisson(expected_arrivals)
            
            for _ in range(num_arrivals):
                if len(self.queues[i]) < self.max_queue_length:
                    # Store arrival time for waiting time calculation
                    self.queues[i].append(self.simulation_time)
                else:
                    # Queue is full, vehicle is lost/diverted
                    self.total_vehicles_lost += 1
    
    def _process_departures(self):
        """
        Remove vehicles from queues when light is green.
        """
        # Determine which directions have green light
        if self.current_phase == 0:  # North-South green
            green_directions = [0, 1]  # North and South
        else:  # East-West green
            green_directions = [2, 3]  # East and West
        
        # Process departures for green directions
        for direction in green_directions:
            if len(self.queues[direction]) > 0:
                # Expected departures = service_rate * timestep_duration
                expected_departures = self.service_rate * self.timestep_duration
                num_departures = np.random.poisson(expected_departures)
                
                # Don't remove more than available
                num_departures = min(num_departures, len(self.queues[direction]))
                
                # Remove vehicles and calculate their waiting time
                for _ in range(num_departures):
                    if len(self.queues[direction]) > 0:
                        arrival_time = self.queues[direction].pop(0)
                        waiting_time = self.simulation_time - arrival_time
                        self.total_waiting_time += waiting_time
                        self.total_vehicles_served += 1
    
    def _calculate_reward(self, switched_too_quickly: bool) -> float:
        """
        Calculate reward based on current state.
        
        Reward = -(queue_north + queue_south + queue_east + queue_west)
                 - 0.5 * sum(waiting_time_all_vehicles)
                 - 10 * (1 if switched_phase_too_quickly else 0)
        
        Args:
            switched_too_quickly (bool): Whether invalid switch was attempted
            
        Returns:
            float: Reward value
        """
        # Penalty for queue lengths
        total_queue = sum(len(q) for q in self.queues)
        queue_penalty = -total_queue
        
        # Penalty for waiting times
        # Calculate current waiting time for all vehicles in queues
        current_waiting_time = 0.0
        for queue in self.queues:
            for arrival_time in queue:
                current_waiting_time += (self.simulation_time - arrival_time)
        
        waiting_penalty = -0.5 * current_waiting_time
        
        # Penalty for switching too quickly
        switch_penalty = -10.0 if switched_too_quickly else 0.0
        
        reward = queue_penalty + waiting_penalty + switch_penalty
        
        return reward
    
    def _get_state(self) -> np.ndarray:
        """
        Get current state representation.
        
        Returns:
            np.ndarray: State vector [6 dimensions]
        """
        state = np.array([
            len(self.queues[0]),  # queue_length_north
            len(self.queues[1]),  # queue_length_south
            len(self.queues[2]),  # queue_length_east
            len(self.queues[3]),  # queue_length_west
            self.current_phase,   # current_phase (0 or 1)
            min(self.time_since_last_change, 60)  # time_since_last_change (capped at 60)
        ], dtype=np.float32)
        
        return state
    
    def _is_done(self) -> bool:
        """
        Check if episode should terminate.
        
        Returns:
            bool: True if episode is done
        """
        # Episode ends after max steps
        if self.current_timestep >= self.max_episode_steps:
            return True
        
        # Episode ends if total queue exceeds 60 (severe congestion)
        total_queue = sum(len(q) for q in self.queues)
        if total_queue > 60:
            return True
        
        return False
    
    def get_total_waiting_time(self) -> float:
        """
        Get cumulative waiting time for all served vehicles.
        
        Returns:
            float: Total waiting time in seconds
        """
        return self.total_waiting_time
    
    def render(self, mode: str = 'human'):
        """
        Render the current state (optional visualization).
        
        Args:
            mode (str): Rendering mode
        """
        if mode == 'human':
            print(f"\n{'='*50}")
            print(f"Timestep: {self.current_timestep} | Simulation Time: {self.simulation_time}s")
            print(f"Current Phase: {'North-South' if self.current_phase == 0 else 'East-West'}")
            print(f"Time Since Last Change: {self.time_since_last_change}s")
            print(f"\nQueue Lengths:")
            for i, name in enumerate(self.direction_names):
                status = "🟢 GREEN" if (self.current_phase == 0 and i < 2) or (self.current_phase == 1 and i >= 2) else "🔴 RED"
                print(f"  {name:6s}: {len(self.queues[i]):2d} vehicles {status}")
            print(f"\nTotal Vehicles Served: {self.total_vehicles_served}")
            print(f"Total Vehicles Lost: {self.total_vehicles_lost}")
            print(f"Average Waiting Time: {self.total_waiting_time / max(1, self.total_vehicles_served):.2f}s")
            print(f"{'='*50}\n")
