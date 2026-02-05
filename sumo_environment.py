"""
SUMO-based Traffic Environment for 4-way intersection simulation.
Integrates SUMO (Simulation of Urban MObility) with DDQN agent.
"""

import os
import sys
import numpy as np
from typing import Tuple, Dict, List

# Check if SUMO is installed
if 'SUMO_HOME' in os.environ:
    tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
    sys.path.append(tools)
else:
    sys.exit("Please declare environment variable 'SUMO_HOME'")

import traci
import sumolib

import config


class SumoTrafficEnvironment:
    """
    SUMO-based traffic intersection environment for reinforcement learning.
    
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
                 sumo_cfg_file: str = 'sumo_files/intersection.sumocfg',
                 use_gui: bool = False,
                 max_episode_steps: int = None,
                 timestep_duration: int = None,
                 max_queue_length: int = None,
                 yellow_time: int = 3):
        """
        Initialize SUMO traffic environment.
        
        Args:
            sumo_cfg_file (str): Path to SUMO configuration file
            use_gui (bool): Whether to use SUMO GUI (slower but visual)
            max_episode_steps (int): Maximum steps per episode
            timestep_duration (int): Duration of each timestep in seconds
            max_queue_length (int): Maximum queue length for state normalization
            yellow_time (int): Duration of yellow light phase (seconds)
        """
        # Convert to absolute path
        if not os.path.isabs(sumo_cfg_file):
            self.sumo_cfg = os.path.abspath(sumo_cfg_file)
        else:
            self.sumo_cfg = sumo_cfg_file
        
        # Verify config file exists
        if not os.path.exists(self.sumo_cfg):
            raise FileNotFoundError(f"SUMO config file not found: {self.sumo_cfg}")
        self.use_gui = use_gui
        self.max_episode_steps = max_episode_steps if max_episode_steps else config.MAX_EPISODE_STEPS
        self.timestep_duration = timestep_duration if timestep_duration else config.TIMESTEP_DURATION
        self.max_queue_length = max_queue_length if max_queue_length else config.MAX_QUEUE_LENGTH
        self.yellow_time = yellow_time
        
        # Traffic light ID (will be set after SUMO starts)
        self.tl_id = 'J1'  # Junction/Traffic light ID
        
        # State variables
        self.current_phase = 0  # 0 = NS green, 1 = EW green
        self.time_since_last_change = 0
        self.current_timestep = 0
        self.total_waiting_time = 0.0
        self.in_yellow_phase = False
        self.yellow_timer = 0
        
        # Edge IDs for 4 directions (incoming lanes)
        self.edges = {
            'north': 'N2J1',  # North to Junction
            'south': 'S2J1',  # South to Junction
            'east': 'E2J1',   # East to Junction
            'west': 'W2J1'    # West to Junction
        }
        
        # Statistics
        self.total_vehicles_served = 0
        self.episode_arrivals = 0
        
        # SUMO process
        self.sumo_running = False
        
    def _start_sumo(self):
        """Start SUMO simulation."""
        if self.sumo_running:
            try:
                traci.close()
            except:
                pass
        
        sumo_binary = 'sumo-gui' if self.use_gui else 'sumo'
        sumo_cmd = [
            sumo_binary,
            '-c', self.sumo_cfg,
            '--start',
            '--quit-on-end',
            '--waiting-time-memory', '10000',
            '--time-to-teleport', '-1'  # Disable teleporting
        ]
        
        try:
            traci.start(sumo_cmd)
            self.sumo_running = True
        except Exception as e:
            print(f"\n ERROR: Failed to start SUMO!")
            print(f"Config file: {self.sumo_cfg}")
            print(f"Error: {e}")
            print(f"\nTroubleshooting:")
            print(f"1. Check if config file exists: {os.path.exists(self.sumo_cfg)}")
            print(f"2. Try running SUMO manually: sumo -c {self.sumo_cfg}")
            print(f"3. Check SUMO_HOME is set: {os.environ.get('SUMO_HOME', 'NOT SET')}")
            raise
        
    def reset(self) -> np.ndarray:
        """
        Reset the environment to initial state.
        
        Returns:
            np.ndarray: Initial state
        """
        # Start or restart SUMO
        self._start_sumo()
        
        # Reset state variables
        self.current_phase = 0
        self.time_since_last_change = 0
        self.current_timestep = 0
        self.total_waiting_time = 0.0
        self.in_yellow_phase = False
        self.yellow_timer = 0
        self.total_vehicles_served = 0
        self.episode_arrivals = 0
        
        # Set initial traffic light phase (North-South green)
        traci.trafficlight.setPhase(self.tl_id, 0)  # Phase 0: NS green, EW red
        
        # Run a few steps to initialize
        for _ in range(5):
            traci.simulationStep()
        
        return self._get_state()
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        Execute one timestep within the environment.
        
        Args:
            action (int): 0 = keep phase, 1 = switch phase
            
        Returns:
            tuple: (next_state, reward, done, info)
        """
        switched_too_quickly = False
        
        # Handle yellow phase transition
        if self.in_yellow_phase:
            self.yellow_timer -= 1
            if self.yellow_timer <= 0:
                # Yellow phase complete, switch to new green phase
                self.current_phase = 1 - self.current_phase
                self._set_green_phase(self.current_phase)
                self.in_yellow_phase = False
                self.time_since_last_change = 0
            
            # Continue simulation during yellow
            for _ in range(self.timestep_duration):
                traci.simulationStep()
        else:
            # Normal green phase
            if action == 1:  # Switch phase requested
                if self.time_since_last_change >= self.timestep_duration:
                    # Initiate yellow phase
                    self._set_yellow_phase()
                    self.in_yellow_phase = True
                    self.yellow_timer = self.yellow_time
                else:
                    switched_too_quickly = True
            
            # Run simulation for timestep duration
            for _ in range(self.timestep_duration):
                traci.simulationStep()
                
            self.time_since_last_change += self.timestep_duration
        
        self.current_timestep += 1
        
        # Calculate reward
        reward = self._calculate_reward(switched_too_quickly)
        
        # Get next state
        next_state = self._get_state()
        
        # Check if episode is done
        done = self._is_done()
        
        # Additional info
        queue_lengths = self._get_queue_lengths()
        info = {
            'total_queue': sum(queue_lengths.values()),
            'avg_queue': sum(queue_lengths.values()) / 4.0,
            'current_phase': self.current_phase,
            'timestep': self.current_timestep,
            'vehicles_served': self.total_vehicles_served,
            'vehicles_lost': 0,  # SUMO doesn't track lost vehicles, always 0
            'vehicles_in_network': traci.vehicle.getIDCount()
        }
        
        return next_state, reward, done, info
    
    def _get_queue_lengths(self) -> Dict[str, int]:
        """
        Get queue lengths for all directions.
        
        Returns:
            dict: Queue lengths for each direction
        """
        queues = {}
        for direction, edge_id in self.edges.items():
            # Get number of halting vehicles on this edge
            halting = traci.edge.getLastStepHaltingNumber(edge_id)
            queues[direction] = min(halting, self.max_queue_length)
        
        return queues
    
    def _get_waiting_times(self) -> Dict[str, float]:
        """
        Get total waiting time for each direction.
        
        Returns:
            dict: Waiting times for each direction
        """
        waiting_times = {}
        for direction, edge_id in self.edges.items():
            waiting_time = traci.edge.getWaitingTime(edge_id)
            waiting_times[direction] = waiting_time
        
        return waiting_times
    
    def _set_green_phase(self, phase: int):
        """
        Set traffic light to green phase.
        
        Args:
            phase (int): 0 = North-South, 1 = East-West
        """
        if phase == 0:
            # North-South green, East-West red
            traci.trafficlight.setPhase(self.tl_id, 0)
        else:
            # East-West green, North-South red
            traci.trafficlight.setPhase(self.tl_id, 2)
    
    def _set_yellow_phase(self):
        """Set traffic light to yellow phase (transition)."""
        if self.current_phase == 0:
            # Transitioning from NS green to EW green
            traci.trafficlight.setPhase(self.tl_id, 1)  # NS yellow
        else:
            # Transitioning from EW green to NS green
            traci.trafficlight.setPhase(self.tl_id, 3)  # EW yellow
    
    def _calculate_reward(self, switched_too_quickly: bool) -> float:
        """
        Calculate reward based on current state.
        
        Args:
            switched_too_quickly (bool): Whether invalid switch was attempted
            
        Returns:
            float: Reward value
        """
        # Get queue lengths
        queue_lengths = self._get_queue_lengths()
        total_queue = sum(queue_lengths.values())
        
        # Get waiting times
        waiting_times = self._get_waiting_times()
        total_waiting = sum(waiting_times.values())
        
        # Reward components
        queue_penalty = -total_queue
        waiting_penalty = -0.5 * total_waiting
        switch_penalty = -10.0 if switched_too_quickly else 0.0
        
        reward = queue_penalty + waiting_penalty + switch_penalty
        
        # Update cumulative waiting time
        self.total_waiting_time += total_waiting
        
        return reward
    
    def _get_state(self) -> np.ndarray:
        """
        Get current state representation.
        
        Returns:
            np.ndarray: State vector [6 dimensions]
        """
        queue_lengths = self._get_queue_lengths()
        
        state = np.array([
            queue_lengths['north'],
            queue_lengths['south'],
            queue_lengths['east'],
            queue_lengths['west'],
            self.current_phase,
            min(self.time_since_last_change, 60)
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
        
        # Episode ends if total queue exceeds threshold
        queue_lengths = self._get_queue_lengths()
        if sum(queue_lengths.values()) > 60:
            return True
        
        return False
    
    def get_total_waiting_time(self) -> float:
        """
        Get cumulative waiting time.
        
        Returns:
            float: Total waiting time in seconds
        """
        return self.total_waiting_time
    
    def render(self, mode: str = 'human'):
        """
        Render the current state (SUMO GUI handles this).
        
        Args:
            mode (str): Rendering mode
        """
        if mode == 'human' and not self.use_gui:
            queue_lengths = self._get_queue_lengths()
            print(f"\n{'='*50}")
            print(f"Timestep: {self.current_timestep}")
            print(f"Current Phase: {'North-South' if self.current_phase == 0 else 'East-West'}")
            print(f"Time Since Last Change: {self.time_since_last_change}s")
            print(f"\nQueue Lengths:")
            for direction, length in queue_lengths.items():
                print(f"  {direction.capitalize():6s}: {length:2d} vehicles")
            print(f"\nVehicles in Network: {traci.vehicle.getIDCount()}")
            print(f"{'='*50}\n")
    
    def close(self):
        """Close SUMO simulation."""
        if self.sumo_running:
            try:
                traci.close()
                self.sumo_running = False
            except:
                pass
    
    def __del__(self):
        """Destructor to ensure SUMO is closed."""
        self.close()
