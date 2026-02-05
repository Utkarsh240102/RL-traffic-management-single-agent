# Traffic Management System Using Double Deep Q-Network (DDQN)

A complete reinforcement learning project that implements an intelligent traffic light controller for a 4-way intersection using Double Deep Q-Network (DDQN) algorithm.

## 📋 Project Overview

This project demonstrates how deep reinforcement learning can optimize traffic flow at intersections by learning to minimize vehicle waiting times and queue lengths. The DDQN agent learns to dynamically adapt traffic light phases based on real-time traffic conditions.

### Key Features

- **Complete DDQN Implementation**: Online and target networks with experience replay
- **Realistic Traffic Simulation**: Poisson arrival process with configurable rates
- **Comprehensive Evaluation**: Comparison with multiple baseline policies
- **Detailed Visualizations**: Training curves, performance comparisons, and queue dynamics
- **Production-Ready Code**: Well-documented, modular, and extensible

## 🎯 Problem Formulation

### State Space (6 dimensions)
- Queue lengths for 4 directions: North, South, East, West (0-20 vehicles each)
- Current phase: 0 (North-South green) or 1 (East-West green)
- Time since last phase change (0-60 seconds)

### Action Space (2 discrete actions)
- **Action 0**: Keep current phase
- **Action 1**: Switch to next phase

### Reward Function
```python
reward = -(queue_north + queue_south + queue_east + queue_west) 
         - 0.5 * sum(waiting_time_all_vehicles)
         - 10 * (1 if switched_phase_too_quickly else 0)
```

### Environment Dynamics
- **Vehicle arrivals**: Poisson process with λ = [0.3, 0.3, 0.2, 0.2] vehicles/sec
- **Vehicle departures**: Service rate μ = 0.5 vehicles/sec when light is green
- **Time step**: 5 seconds of simulation time
- **Episode length**: 500 timesteps (~40 minutes simulated traffic)

## 🏗️ Project Structure

```
traffic_ddqn_project/
│
├── config.py               # All hyperparameters and configuration
├── utils.py                # Helper functions and utilities
├── network.py              # Neural network architecture
├── replay_buffer.py        # Experience replay buffer
├── environment.py          # Traffic environment simulation
├── agent.py                # DDQN agent implementation
├── train.py                # Training loop and functions
├── evaluate.py             # Evaluation and baseline policies
├── main.py                 # Main entry point
│
├── checkpoints/            # Training checkpoints (generated)
├── models/                 # Final trained models (generated)
├── results/                # Plots and visualizations (generated)
└── logs/                   # Training logs (generated)
```

## 🔧 Installation

### Requirements

- Python 3.8 or higher
- PyTorch 2.0+
- NumPy
- Matplotlib
- Pandas

### Setup

1. Clone or download this project:
```bash
cd traffic_ddqn_project
```

2. Install dependencies:
```bash
pip install torch numpy matplotlib pandas
```

Or create a requirements.txt:
```bash
pip install -r requirements.txt
```

**requirements.txt**:
```
torch>=2.0.0
numpy>=1.24.0
matplotlib>=3.7.0
pandas>=2.0.0
```

## 🚀 Usage

### Running the Complete Project

**Option 1: Simple Environment (Fast, for prototyping)**

To train the agent and generate all results, simply run:

```bash
python main.py
```

This will:
1. Initialize the environment and DDQN agent
2. Train for 1000 episodes (~15-30 minutes on modern CPU)
3. Evaluate the trained agent
4. Compare with baseline policies (Fixed-Time, Random, Greedy)
5. Generate visualizations and save results

**Option 2: SUMO Environment (Realistic traffic simulation)**

For realistic traffic simulation with SUMO:

```bash
# First, check if SUMO is installed
python check_sumo.py

# Train with SUMO
python main_sumo.py --train --episodes 100

# Evaluate with SUMO
python main_sumo.py --eval --eval-episodes 10

# Train with visual GUI (slower but you can see traffic)
python main_sumo.py --train --gui --episodes 50
```

See [SUMO_README.md](SUMO_README.md) for detailed SUMO installation and usage instructions

### Training Only

To train the agent separately:

```python
from environment import TrafficEnvironment
from agent import DDQNAgent
from train import train_ddqn
import config
from utils import set_seed

set_seed(42)
env = TrafficEnvironment()
agent = DDQNAgent()
rewards = train_ddqn(env, agent, num_episodes=1000)
agent.save('models/my_model.pth')
```

### Evaluation Only

To evaluate a trained model:

```python
from environment import TrafficEnvironment
from agent import DDQNAgent
from evaluate import evaluate_agent

env = TrafficEnvironment()
agent = DDQNAgent()
agent.load('models/ddqn_traffic_final.pth')
metrics = evaluate_agent(env, agent, num_episodes=100)
print(metrics)
```

### Custom Configuration

Modify hyperparameters in [config.py](config.py):

```python
# Example: Train for more episodes with different learning rate
NUM_EPISODES = 2000
LEARNING_RATE = 0.0005
```

## 📊 Expected Results

After training, you should see:

### Performance Targets
- **Training convergence**: Within 600-800 episodes
- **Waiting time reduction**: 30-50% compared to fixed-time controller
- **Stable performance**: Consistent across evaluation episodes
- **Adaptive behavior**: Longer green phases for congested directions

### Generated Files

1. **Model checkpoints**: `checkpoints/episode_*.pth`
2. **Final model**: `models/ddqn_traffic_final.pth`
3. **Training curves**: `results/training_curves.png`
4. **Performance comparison**: `results/comparison.png`
5. **Queue dynamics**: `results/queue_dynamics.png`
6. **Metrics CSV**: `results/evaluation_metrics.csv`
7. **Training log**: `logs/training_log.csv`

## 🧠 Algorithm Details

### DDQN Implementation

The Double Deep Q-Network addresses Q-value overestimation in standard DQN:

1. **Two Networks**:
   - **Online Network**: Updated every training step, used for action selection
   - **Target Network**: Synchronized every 10 episodes, provides stable targets

2. **DDQN Target Calculation**:
```python
# Online network selects best next action
best_next_actions = online_network(next_states).argmax(dim=1)

# Target network evaluates the selected action
next_q_values = target_network(next_states).gather(1, best_next_actions)

# Calculate TD target
td_targets = rewards + gamma * next_q_values * (1 - dones)
```

3. **Experience Replay**: Breaks correlation between consecutive experiences

4. **Epsilon-Greedy Exploration**: 
   - Starts at ε=1.0 (full exploration)
   - Decays by 0.995 each episode
   - Minimum ε=0.01 (maintains 1% exploration)

### Network Architecture

```
Input Layer:     6 neurons (state features)
Hidden Layer 1:  128 neurons + ReLU
Hidden Layer 2:  128 neurons + ReLU
Output Layer:    2 neurons (Q-values for each action)
```

## 📈 Hyperparameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| Learning Rate | 0.001 | Adam optimizer learning rate |
| Gamma (γ) | 0.95 | Discount factor |
| Epsilon Start | 1.0 | Initial exploration rate |
| Epsilon Decay | 0.995 | Decay rate per episode |
| Epsilon Min | 0.01 | Minimum exploration rate |
| Batch Size | 64 | Training batch size |
| Replay Buffer | 10,000 | Experience buffer capacity |
| Target Update | 10 episodes | Frequency to sync target network |
| Hidden Layers | 128 neurons | Size of hidden layers |

## 🎓 Educational Value

This project is designed as a comprehensive semester project for beginners in reinforcement learning. It covers:

- **RL Fundamentals**: State space, action space, reward design
- **Deep Learning**: Neural network architecture, PyTorch implementation
- **Advanced RL**: DDQN algorithm, experience replay, target networks
- **Engineering**: Modular code design, evaluation methodology, visualization
- **Traffic Theory**: Queue theory, Poisson processes, service rates

## 🔍 Baseline Comparisons

The project includes three baseline policies for comparison:

1. **Fixed-Time Controller**: 30-second cycles (realistic baseline)
2. **Random Policy**: Random action selection (lower bound)
3. **Greedy Policy**: Always switches to longest queue direction

## 📝 Code Quality Features

- ✅ Comprehensive docstrings for all classes and functions
- ✅ Type hints for better code readability
- ✅ PEP 8 style compliance
- ✅ Error handling and validation
- ✅ Modular and extensible design
- ✅ Reproducible results with fixed seeds
- ✅ Detailed logging and progress tracking

## 🐛 Troubleshooting

### Issue: Training is very slow
- **Solution**: Reduce `NUM_EPISODES` in config.py or use GPU if available

### Issue: Results are not reproducible
- **Solution**: Ensure `set_seed()` is called before creating environment/agent

### Issue: Agent not learning (flat reward curve)
- **Solution**: 
  - Check epsilon decay (should decrease over time)
  - Verify replay buffer is filling up
  - Ensure target network is updating

### Issue: Memory error
- **Solution**: Reduce `REPLAY_BUFFER_SIZE` in config.py

## 📊 Example Console Output

```
======================================================================
                TRAFFIC MANAGEMENT SYSTEM USING DDQN                
      4-Way Intersection Control with Reinforcement Learning        
======================================================================

STEP 1: INITIALIZATION
✓ Random seed set to 42
✓ Environment created
✓ DDQN Agent created

STEP 2: TRAINING DDQN AGENT
Episode 50/1000 (5.0%) | Reward: -1234.56 | Avg Reward: -1500.23 | ...
Episode 100/1000 (10.0%) | Reward: -1050.45 | Avg Reward: -1200.34 | ...
...

STEP 3: EVALUATING TRAINED AGENT
Average Waiting Time: 45.23s (±5.12)
Average Queue Length: 3.45 (±0.89)

STEP 4: BASELINE COMPARISONS
...

Key Result:
  DDQN reduced average waiting time by 42.5% compared to fixed-time policy
```

## 🚦 Real-World Applications

This project demonstrates concepts applicable to:

- Urban traffic management systems
- Adaptive traffic signal control
- Smart city infrastructure
- Resource allocation problems
- Sequential decision-making under uncertainty

## 🎮 SUMO Integration

This project now supports **SUMO (Simulation of Urban MObility)** for realistic traffic simulation!

### Why SUMO?

- **Realistic vehicle dynamics**: Acceleration, deceleration, car-following models
- **Visual simulation**: Watch your agent control traffic in real-time
- **Industry standard**: Used for real traffic research and planning
- **Accurate metrics**: Precise waiting times and throughput measurements

### Quick Start with SUMO

```bash
# Check SUMO installation
python check_sumo.py

# Train agent on realistic traffic
python main_sumo.py --train --episodes 100

# Watch your agent in action (with GUI)
python main_sumo.py --eval --gui
```

### Files Structure with SUMO

```
traffic_ddqn_project/
├── main.py                 # Simple environment (fast prototyping)
├── main_sumo.py           # SUMO environment (realistic validation)
├── sumo_environment.py    # SUMO wrapper class
├── check_sumo.py          # Installation checker
├── SUMO_README.md         # Detailed SUMO guide
│
└── sumo_files/            # SUMO configuration
    ├── intersection.net.xml      # Road network
    ├── intersection.rou.xml      # Traffic flows
    └── intersection.sumocfg      # Main config
```

For detailed SUMO installation and usage, see **[SUMO_README.md](SUMO_README.md)**

## 📚 References

- [Playing Atari with Deep Reinforcement Learning](https://arxiv.org/abs/1312.5602) - DQN paper
- [Deep Reinforcement Learning with Double Q-learning](https://arxiv.org/abs/1509.06461) - DDQN paper
- [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/the-book.html) - Sutton & Barto

## 🤝 Contributing

This is an educational project. Feel free to:
- Extend with more complex intersection configurations
- Implement additional RL algorithms (A3C, PPO, etc.)
- Add more sophisticated traffic patterns
- Improve visualization and analysis tools

## 📄 License

This project is provided for educational purposes. Feel free to use and modify for learning.

## ✨ Acknowledgments

Developed as a semester project for demonstrating reinforcement learning applications in traffic management. Special thanks to the RL and traffic engineering research communities for inspiring this work.

---

**Note**: This project is designed for educational purposes and demonstrates key concepts in reinforcement learning. For production traffic systems, additional considerations like safety constraints, real-time performance, and regulatory compliance would be necessary.
