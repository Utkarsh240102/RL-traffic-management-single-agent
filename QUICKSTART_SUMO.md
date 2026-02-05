# Quick Start Guide for SUMO Integration

## 🎯 What You Need to Do

### Step 1: Install SUMO

**Windows:**
```cmd
# Download from: https://www.eclipse.org/sumo/
# Install, then set environment variable:
setx SUMO_HOME "C:\Program Files (x86)\Eclipse\Sumo"

# Restart your terminal/PowerShell
```

**Linux (Ubuntu/Debian):**
```bash
sudo add-apt-repository ppa:sumo/stable
sudo apt-get update
sudo apt-get install sumo sumo-tools sumo-doc
export SUMO_HOME="/usr/share/sumo"
echo 'export SUMO_HOME="/usr/share/sumo"' >> ~/.bashrc
source ~/.bashrc
```

**macOS:**
```bash
brew install sumo
export SUMO_HOME="/usr/local/opt/sumo/share/sumo"
echo 'export SUMO_HOME="/usr/local/opt/sumo/share/sumo"' >> ~/.zshrc
source ~/.zshrc
```

### Step 2: Install Python Requirements

```bash
pip install -r requirements.txt
```

This installs:
- torch
- numpy
- matplotlib
- pandas
- **traci** (SUMO Python interface)
- **sumolib** (SUMO utilities)

### Step 3: Verify Installation

```bash
python check_sumo.py
```

This will check:
- ✓ SUMO_HOME is set
- ✓ SUMO binary is accessible
- ✓ TraCI module is installed
- ✓ Configuration files exist

### Step 4: Run Your First SUMO Simulation

**Option A: Quick test (10 episodes, no GUI)**
```bash
python main_sumo.py --train --episodes 10
```

**Option B: Watch it work (with GUI)**
```bash
python main_sumo.py --train --episodes 10 --gui
```

**Option C: Full training**
```bash
python main_sumo.py --train --eval --episodes 100 --eval-episodes 20
```

## 📊 What's Different from Simple Environment?

| Feature | Simple (`main.py`) | SUMO (`main_sumo.py`) |
|---------|-------------------|---------------------|
| **Speed** | ⚡ Very Fast (10-20 min) | 🐢 Slower (30-60 min) |
| **Realism** | Abstract queue model | Realistic vehicle simulation |
| **Visualization** | Text output | 3D GUI with moving cars |
| **Use Case** | Quick prototyping | Realistic validation |

## 🎓 Recommended Workflow

1. **Start Simple** (Day 1)
   ```bash
   python main.py
   ```
   - Fast training
   - Understand the algorithm
   - Debug and experiment

2. **Add SUMO** (Day 2-3)
   ```bash
   python check_sumo.py
   python main_sumo.py --train --episodes 50
   ```
   - Validate on realistic traffic
   - See your agent in action
   - Impress your professor! 🎓

## 🆘 Common Issues

### "SUMO_HOME not set"
```bash
# Windows
setx SUMO_HOME "C:\Program Files (x86)\Eclipse\Sumo"
# Then restart PowerShell

# Linux/Mac
export SUMO_HOME=/usr/share/sumo
```

### "sumo: command not found"
- SUMO not installed or not in PATH
- Reinstall SUMO and add to PATH

### "Could not connect to TraCI"
- Another SUMO instance might be running
- Close all SUMO windows and try again

### Training is very slow
- Use without GUI: remove `--gui` flag
- Reduce episodes for testing
- Train on simple environment first

## 💡 Pro Tips

1. **Test first**: Start with 10-20 episodes to verify everything works
2. **No GUI for training**: Much faster without visualization
3. **GUI for demo**: Use `--gui` when showcasing your work
4. **Save checkpoints**: SUMO training takes time, save progress
5. **Compare both**: Run simple environment AND SUMO for comparison

## 📁 Files You'll Get

After running SUMO simulation:

```
models/
└── ddqn_traffic_sumo.pth      # Trained model on SUMO

results/
├── training_curves_sumo.png    # Training progress
└── comparison.png              # DDQN vs baselines

logs/
└── training_log.csv            # Detailed metrics
```

## 🎯 Expected Results

With SUMO, you should see:
- **Waiting time reduction**: 20-40% vs fixed-time control
- **Adaptive behavior**: Longer green for congested directions
- **Realistic metrics**: Actual vehicle waiting times
- **Visual validation**: See cars queuing and moving

## 🚀 Ready to Start?

```bash
# 1. Check installation
python check_sumo.py

# 2. If all checks pass, run a quick test
python main_sumo.py --train --episodes 10

# 3. If it works, run full training
python main_sumo.py --train --episodes 100

# 4. Show your professor the GUI version
python main_sumo.py --eval --gui --eval-episodes 5
```

## 📚 Need More Help?

- **Detailed guide**: See [SUMO_README.md](SUMO_README.md)
- **SUMO documentation**: https://sumo.dlr.de/docs/
- **TraCI tutorial**: https://sumo.dlr.de/docs/TraCI.html

---

**You've got this! 🎉 Start with the simple environment, then add SUMO for the wow factor!**
