"""
SUMO Installation Checker

This script verifies that SUMO is properly installed and configured.
"""

import os
import sys
import subprocess


def check_sumo_home():
    """Check if SUMO_HOME environment variable is set."""
    print("="*60)
    print("SUMO Installation Checker")
    print("="*60)
    
    if 'SUMO_HOME' in os.environ:
        sumo_home = os.environ['SUMO_HOME']
        print(f"\n✓ SUMO_HOME is set: {sumo_home}")
        
        # Check if directory exists
        if os.path.exists(sumo_home):
            print(f"✓ SUMO_HOME directory exists")
        else:
            print(f"✗ SUMO_HOME directory does not exist!")
            return False
    else:
        print("\n✗ SUMO_HOME environment variable is not set!")
        print("\nPlease set SUMO_HOME:")
        print("  Windows: setx SUMO_HOME \"C:\\Program Files (x86)\\Eclipse\\Sumo\"")
        print("  Linux:   export SUMO_HOME=/usr/share/sumo")
        print("  Mac:     export SUMO_HOME=/usr/local/opt/sumo/share/sumo")
        return False
    
    return True


def check_sumo_binary():
    """Check if SUMO binary is accessible."""
    try:
        result = subprocess.run(['sumo', '--version'], 
                               capture_output=True, 
                               text=True, 
                               timeout=5)
        if result.returncode == 0:
            version = result.stdout.strip().split('\n')[0]
            print(f"✓ SUMO binary found: {version}")
            return True
        else:
            print("✗ SUMO binary not accessible")
            return False
    except FileNotFoundError:
        print("✗ SUMO binary not found in PATH")
        print("\nPlease add SUMO to your PATH or reinstall SUMO")
        return False
    except Exception as e:
        print(f"✗ Error checking SUMO binary: {e}")
        return False


def check_sumo_gui():
    """Check if SUMO GUI is accessible."""
    try:
        result = subprocess.run(['sumo-gui', '--version'], 
                               capture_output=True, 
                               text=True, 
                               timeout=5)
        if result.returncode == 0:
            print(f"✓ SUMO GUI found")
            return True
        else:
            print("⚠ SUMO GUI not accessible (optional)")
            return True  # Not critical
    except FileNotFoundError:
        print("⚠ SUMO GUI not found (optional - can still use headless mode)")
        return True  # Not critical
    except Exception as e:
        print(f"⚠ Error checking SUMO GUI: {e}")
        return True  # Not critical


def check_traci():
    """Check if TraCI (Python interface) is available."""
    try:
        import traci
        print(f"✓ TraCI module imported successfully")
        return True
    except ImportError:
        print("✗ TraCI module not found!")
        print("\nPlease install TraCI:")
        print("  pip install traci sumolib")
        return False


def check_sumolib():
    """Check if sumolib is available."""
    try:
        import sumolib
        print(f"✓ sumolib module imported successfully")
        return True
    except ImportError:
        print("✗ sumolib module not found!")
        print("\nPlease install sumolib:")
        print("  pip install sumolib")
        return False


def check_sumo_files():
    """Check if SUMO configuration files exist."""
    files = [
        'sumo_files/intersection.net.xml',
        'sumo_files/intersection.rou.xml',
        'sumo_files/intersection.sumocfg'
    ]
    
    all_exist = True
    for file in files:
        if os.path.exists(file):
            print(f"✓ {file} exists")
        else:
            print(f"✗ {file} not found!")
            all_exist = False
    
    return all_exist


def main():
    """Run all checks."""
    checks = [
        ("SUMO_HOME", check_sumo_home),
        ("SUMO Binary", check_sumo_binary),
        ("SUMO GUI", check_sumo_gui),
        ("TraCI Python Module", check_traci),
        ("sumolib Python Module", check_sumolib),
        ("SUMO Configuration Files", check_sumo_files)
    ]
    
    results = []
    for name, check_func in checks:
        print(f"\nChecking {name}...")
        result = check_func()
        results.append((name, result))
    
    # Summary
    print("\n" + "="*60)
    print("Summary")
    print("="*60)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status} - {name}")
    
    print(f"\n{passed}/{total} checks passed")
    
    if passed == total:
        print("\n✓ Your SUMO installation is ready!")
        print("\nYou can now run:")
        print("  python main_sumo.py --train --episodes 50")
    else:
        print("\n✗ Please fix the issues above before running SUMO simulations")
        print("\nRefer to SUMO_README.md for detailed installation instructions")
    
    print("="*60 + "\n")
    
    return passed == total


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
