"""
Test SUMO Environment - Simple verification script

This script tests if SUMO can run a simple simulation without the RL agent.
"""

import os
import sys

# Check SUMO_HOME
if 'SUMO_HOME' not in os.environ:
    sys.exit("ERROR: SUMO_HOME environment variable not set!")

tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
sys.path.append(tools)

import traci

def test_sumo():
    """Test basic SUMO functionality."""
    print("="*60)
    print("Testing SUMO Environment")
    print("="*60)
    
    # Get absolute path to config
    sumo_cfg = os.path.abspath('sumo_files/intersection.sumocfg')
    print(f"\nConfig file: {sumo_cfg}")
    print(f"Config exists: {os.path.exists(sumo_cfg)}")
    
    # Check network and route files
    net_file = os.path.abspath('sumo_files/intersection.net.xml')
    rou_file = os.path.abspath('sumo_files/intersection.rou.xml')
    print(f"Network file: {net_file}")
    print(f"Network exists: {os.path.exists(net_file)}")
    print(f"Route file: {rou_file}")
    print(f"Route exists: {os.path.exists(rou_file)}")
    
    if not all([os.path.exists(sumo_cfg), os.path.exists(net_file), os.path.exists(rou_file)]):
        print("\n✗ ERROR: Required files not found!")
        return False
    
    print("\n✓ All required files exist")
    
    # Try to start SUMO
    print("\nStarting SUMO...")
    sumo_cmd = [
        'sumo',  # Use headless mode for testing
        '-c', sumo_cfg,
        '--start',
        '--quit-on-end'
    ]
    
    try:
        traci.start(sumo_cmd)
        print("✓ SUMO started successfully")
        
        # Run a few steps
        print("\nRunning 50 simulation steps...")
        for step in range(50):
            traci.simulationStep()
            if step % 10 == 0:
                vehicles = traci.vehicle.getIDCount()
                print(f"  Step {step}: {vehicles} vehicles in network")
        
        print("\n✓ Simulation steps completed")
        
        # Get traffic light info
        tl_id = 'J1'
        print(f"\nTraffic Light ID: {tl_id}")
        phase = traci.trafficlight.getPhase(tl_id)
        print(f"Current phase: {phase}")
        
        # Test edge info
        edge_id = 'N2J1'
        print(f"\nTesting edge: {edge_id}")
        halting = traci.edge.getLastStepHaltingNumber(edge_id)
        waiting_time = traci.edge.getWaitingTime(edge_id)
        print(f"  Halting vehicles: {halting}")
        print(f"  Waiting time: {waiting_time}s")
        
        # Close SUMO
        traci.close()
        print("\n✓ SUMO closed successfully")
        
        print("\n" + "="*60)
        print("✓ ALL TESTS PASSED!")
        print("="*60)
        print("\nYou can now run: python main_sumo.py --train --episodes 10")
        return True
        
    except Exception as e:
        print(f"\n✗ ERROR: {e}")
        print("\nTroubleshooting:")
        print("1. Try running SUMO manually:")
        print(f"   sumo -c {sumo_cfg}")
        print("2. Check SUMO installation:")
        print(f"   sumo --version")
        print("3. Check network file:")
        print(f"   sumo -n {net_file} --route-files {rou_file}")
        
        try:
            traci.close()
        except:
            pass
        
        return False

if __name__ == "__main__":
    success = test_sumo()
    sys.exit(0 if success else 1)
