"""
Configuration file containing all hyperparameters for the Traffic DDQN project.
"""

# Environment Parameters
ARRIVAL_RATES = [0.3, 0.3, 0.2, 0.2]  # vehicles/sec for N, S, E, W
SERVICE_RATE = 0.5  # vehicles/sec when green
MAX_QUEUE_LENGTH = 20
TIMESTEP_DURATION = 5  # seconds
MAX_EPISODE_STEPS = 500

# Network Architecture
STATE_DIM = 6
ACTION_DIM = 2
HIDDEN_DIM = 128
NUM_HIDDEN_LAYERS = 2

# DDQN Hyperparameters
LEARNING_RATE = 0.001
GAMMA = 0.95
EPSILON_START = 1.0
EPSILON_DECAY = 0.995
EPSILON_MIN = 0.01
BATCH_SIZE = 64
REPLAY_BUFFER_SIZE = 10000
TARGET_UPDATE_FREQ = 10  # episodes

# Training Parameters
NUM_EPISODES = 1000
EVAL_EPISODES = 100
CHECKPOINT_FREQ = 100
LOG_FREQ = 50

# Random Seed
RANDOM_SEED = 42
