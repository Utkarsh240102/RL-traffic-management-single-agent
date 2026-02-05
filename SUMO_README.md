# SUMO Integration Guide

This guide explains how to run the Traffic DDQN project with SUMO (Simulation of Urban MObility) for realistic traffic simulation.

## 📦 What is SUMO?

SUMO is an open-source, microscopic traffic simulation software that provides:
- Realistic vehicle dynamics
- Complex intersection modeling
- Accurate traffic flow simulation
- Visual representation of traffic

## 🔧 Installation

### 1. Install SUMO

#### Windows:
1. Download SUMO from: https://www.eclipse.org/sumo/
2. Install to default location (e.g., `C:\Program Files (x86)\Eclipse\Sumo`)
3. Set environment variable:
```cmd
setx SUMO_HOME "C:\Program Files (x86)\Eclipse\Sumo"
```

#### Linux (Ubuntu/Debian):
```bash
sudo add-apt-repository ppa:sumo/stable
sudo apt-get update
sudo apt-get install sumo sumo-tools sumo-doc
export SUMO_HOME="/usr/share/sumo"
echo 'export SUMO_HOME="/usr/share/sumo"' >> ~/.bashrc
```

#### macOS:
```bash
brew install sumo
export SUMO_HOME="/usr/local/opt/sumo/share/sumo"
echo 'export SUMO_HOME="/usr/local/opt/sumo/share/sumo"' >> ~/.zshrc
```

### 2. Verify Installation

```bash
# Check if SUMO is installed
sumo --version

# Check if TraCI (Python interface) is available
python -c "import traci; print('TraCI works!')"
```

### 3. Install Python Dependencies

```bash
pip install -r requirements.txt
```

This installs:
- `traci` - SUMO Python API
- `sumolib` - SUMO helper library
- All other project dependencies

## 🏗️ SUMO Files Structure

The `sumo_files/` directory contains:

```
sumo_files/
├── intersection.net.xml     # Network definition (roads, junctions)
├── intersection.rou.xml     # Route/flow definitions (vehicles)
└── intersection.sumocfg     # Main SUMO configuration
```

### Network Details

**4-Way Intersection:**
- Each direction has 200m approach lane
- Speed limit: 13.89 m/s (50 km/h)
- Traffic light at center junction

**Traffic Flows:**
- North: 0.3 vehicles/sec (1080 veh/hour)
- South: 0.3 vehicles/sec (1080 veh/hour)
- East: 0.2 vehicles/sec (720 veh/hour)
- West: 0.2 vehicles/sec (720 veh/hour)

## 🚀 Running with SUMO

### Quick Start

**Train agent on SUMO:**
```bash
python main_sumo.py --train --episodes 100
```

**Evaluate trained agent:**
```bash
python main_sumo.py --eval --eval-episodes 10
```

**Train with visual GUI (slower but you can see traffic):**
```bash
python main_sumo.py --train --episodes 50 --gui
```

### Command-Line Options

```bash
python main_sumo.py [options]

Options:
  --gui                 Use SUMO GUI (visual simulation)
  --train               Train a new agent
  --eval                Evaluate existing agent
  --episodes N          Number of training episodes (default: 100)
  --eval-episodes N     Number of evaluation episodes (default: 10)
  --model PATH          Model save/load path (default: models/ddqn_traffic_sumo.pth)
```

### Examples

**Full training and evaluation:**
```bash
python main_sumo.py --train --eval --episodes 200 --eval-episodes 20
```

**Train with GUI to watch learning:**
```bash
python main_sumo.py --train --gui --episodes 50
```

**Evaluate with custom model:**
```bash
python main_sumo.py --eval --model models/my_model.pth --eval-episodes 50
```

## 📊 Comparison: Simple Environment vs SUMO

| Feature | Simple Environment | SUMO Environment |
|---------|-------------------|------------------|
| **Speed** | Very Fast | Slower (realistic simulation) |
| **Realism** | Abstract (Poisson arrivals) | Realistic (vehicle dynamics) |
| **Visualization** | Text output | Visual GUI available |
| **Traffic Model** | Queue-based | Microscopic simulation |
| **Training Time** | ~10-20 minutes | ~30-60 minutes |
| **Use Case** | Quick prototyping, debugging | Realistic validation |

## 🎯 Key Differences in SUMO Environment

### 1. State Representation
- Queue lengths measured from actual halting vehicles
- Real-time vehicle positions and speeds
- Accurate waiting times from SUMO

### 2. Action Effects
- Yellow phase transition (3 seconds)
- Realistic vehicle acceleration/deceleration
- Traffic wave propagation

### 3. Reward Signal
- Based on actual SUMO metrics
- More accurate waiting time calculation
- Real vehicle throughput

## 🐛 Troubleshooting

### Error: "SUMO_HOME environment variable not set"
**Solution:** Set SUMO_HOME to your SUMO installation directory
```bash
# Windows
set SUMO_HOME=C:\Program Files (x86)\Eclipse\Sumo

# Linux/Mac
export SUMO_HOME=/usr/share/sumo
```

### Error: "Could not connect to TraCI server"
**Solution:** 
- Check if SUMO is properly installed: `sumo --version`
- Ensure no other SUMO instances are running
- Try without GUI first: `python main_sumo.py --train` (without --gui)

### Error: "Network file not found"
**Solution:** Make sure you're running from the project root directory where `sumo_files/` exists

### SUMO GUI is very slow
**Solution:** 
- Use without GUI for training: remove `--gui` flag
- Reduce visualization quality in SUMO GUI settings
- Train on simple environment first, then validate on SUMO

### Python can't find traci module
**Solution:**
```bash
pip install traci sumolib
# OR
pip install -r requirements.txt
```

## 📈 Expected Results with SUMO

Training on SUMO typically shows:

- **Convergence:** Slower than simple environment (more complex dynamics)
- **Performance:** 20-40% improvement over fixed-time control
- **Episodes needed:** 200-500 for stable performance
- **Variation:** Higher variance due to stochastic vehicle behavior

## 🔬 Advanced Usage

### Modifying Traffic Patterns

Edit `sumo_files/intersection.rou.xml` to change traffic flows:

```xml
<!-- Example: Increase North-South traffic -->
<flow id="flow_N2S" type="car" route="route_N2S" 
      vehsPerHour="1500" .../>  <!-- Changed from 1080 -->
```

### Changing Network Topology

Edit `sumo_files/intersection.net.xml` or use SUMO's netedit tool:

```bash
netedit sumo_files/intersection.net.xml
```

### Custom Reward Functions

Modify `_calculate_reward()` in `sumo_environment.py`:

```python
def _calculate_reward(self, switched_too_quickly: bool) -> float:
    # Custom reward logic using SUMO metrics
    queue_lengths = self._get_queue_lengths()
    waiting_times = self._get_waiting_times()
    
    # Your reward formula here
    reward = -sum(queue_lengths.values()) - 0.5 * sum(waiting_times.values())
    return reward
```

## 📚 SUMO Resources

- **Official Documentation:** https://sumo.dlr.de/docs/
- **TraCI Tutorial:** https://sumo.dlr.de/docs/TraCI.html
- **Network Editor:** https://sumo.dlr.de/docs/Netedit/index.html
- **Example Networks:** https://github.com/eclipse/sumo/tree/main/tests

## 🎓 Learning Path

1. **Start Simple:** Train on simple environment (`main.py`)
2. **Validate on SUMO:** Test trained agent on SUMO
3. **Train on SUMO:** Train directly on SUMO for best results
4. **Experiment:** Modify traffic patterns and network

## 💡 Tips for Success

1. **Start without GUI:** Train faster, add GUI for visualization later
2. **Use fewer episodes initially:** Test with 50-100 episodes first
3. **Check SUMO logs:** Located in simulation output if errors occur
4. **Monitor queue lengths:** Use `env.render()` to debug
5. **Save checkpoints:** SUMO training takes longer, save progress

## 🤝 Integration with Existing Code

The SUMO environment (`SumoTrafficEnvironment`) is a drop-in replacement for `TrafficEnvironment`:

```python
# Simple environment
from environment import TrafficEnvironment
env = TrafficEnvironment()

# SUMO environment (same interface!)
from sumo_environment import SumoTrafficEnvironment  
env = SumoTrafficEnvironment(use_gui=False)

# Rest of the code remains the same
agent = DDQNAgent()
train_ddqn(env, agent)
```

---

**Note:** SUMO provides realistic validation but requires proper installation. If you encounter issues, start with the simple environment and add SUMO integration later.
