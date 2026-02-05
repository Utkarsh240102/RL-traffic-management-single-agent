"""
Generate SUMO Network Files

This script generates a valid 4-way intersection network using SUMO's netgenerate tool.
"""

import os
import sys
import subprocess

if 'SUMO_HOME' not in os.environ:
    sys.exit("ERROR: SUMO_HOME not set")

# Add SUMO tools to path
tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
sys.path.append(tools)

def generate_network():
    """Generate network using netgenerate."""
    print("Generating 4-way intersection network...")
    
    # Change to sumo_files directory
    os.chdir('sumo_files')
    
    # Method 1: Use netgenerate to create a simple cross intersection
    cmd = [
        'netgenerate',
        '--grid',
        '--grid.x-number=1',
        '--grid.y-number=1',
        '--grid.x-length=200',
        '--grid.y-length=200',
        '--default.lanenumber=1',
        '--default.speed=13.89',
        '--tls.guess=true',
        '--output-file=intersection_generated.net.xml'
    ]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0:
            print("✓ Network generated: intersection_generated.net.xml")
            
            # Update config to use generated network
            with open('intersection.sumocfg', 'r') as f:
                config = f.read()
            
            config = config.replace('intersection.net.xml', 'intersection_generated.net.xml')
            
            with open('intersection.sumocfg', 'w') as f:
                f.write(config)
            
            print("✓ Config updated")
            
            # Test the network
            print("\nTesting network...")
            test_cmd = ['sumo', '-n', 'intersection_generated.net.xml', '--duration-log.statistics']
            result = subprocess.run(test_cmd, capture_output=True, text=True, timeout=5)
            
            if result.returncode == 0:
                print("✓ Network validation successful!")
                return True
            else:
                print("✗ Network validation failed:")
                print(result.stderr)
                return False
        else:
            print("✗ Failed to generate network:")
            print(result.stderr)
            return False
            
    except Exception as e:
        print(f"✗ Error: {e}")
        return False

if __name__ == "__main__":
    success = generate_network()
    if success:
        print("\n✓ Network ready! You can now run:")
        print("  cd ..")
        print("  python main_sumo.py --train --episodes 10")
    else:
        print("\n✗ Network generation failed")
        print("Falling back to simple environment: python main.py")
    
    sys.exit(0 if success else 1)
