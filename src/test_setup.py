"""
Test CARLA connection and environment setup
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

def test_imports():
    """Test that all required packages are installed."""
    print("Testing imports...")
    
    try:
        import carla
        print(f"✓ CARLA {carla.__version__}")
    except ImportError as e:
        print(f"✗ CARLA not found: {e}")
        return False
    
    try:
        import torch
        print(f"✓ PyTorch {torch.__version__}")
    except ImportError as e:
        print(f"✗ PyTorch not found: {e}")
        return False
    
    try:
        import gymnasium
        print(f"✓ Gymnasium {gymnasium.__version__}")
    except ImportError as e:
        print(f"✗ Gymnasium not found: {e}")
        return False
    
    try:
        import stable_baselines3
        print(f"✓ Stable-Baselines3 {stable_baselines3.__version__}")
    except ImportError as e:
        print(f"✗ Stable-Baselines3 not found: {e}")
        return False
    
    try:
        import numpy
        print(f"✓ NumPy {numpy.__version__}")
    except ImportError as e:
        print(f"✗ NumPy not found: {e}")
        return False
    
    try:
        import yaml
        print(f"✓ PyYAML")
    except ImportError as e:
        print(f"✗ PyYAML not found: {e}")
        return False
    
    print("\n✓ All imports successful!\n")
    return True


def test_carla_connection():
    """Test connection to CARLA server."""
    import carla
    
    print("Testing CARLA connection...")
    
    try:
        client = carla.Client('localhost', 2000)
        client.set_timeout(5.0)
        world = client.get_world()
        
        print(f"✓ Connected to CARLA server")
        print(f"  Map: {world.get_map().name}")
        print(f"  Weather: {world.get_weather()}")
        
        return True
        
    except Exception as e:
        print(f"✗ Could not connect to CARLA: {e}")
        print("\nMake sure CARLA is running:")
        print("  cd C:\\CARLA")
        print("  .\\CarlaUE4.exe")
        return False


def test_config():
    """Test config loading."""
    from utils import load_config
    
    print("\nTesting configuration...")
    
    try:
        config_path = Path(__file__).parent.parent / 'config' / 'config.yaml'
        config = load_config(str(config_path))
        
        print(f"✓ Config loaded successfully")
        print(f"  Town: {config['carla']['town']}")
        print(f"  Vehicle: {config['vehicle']['blueprint']}")
        
        # Check cruise condition
        alpha = config['reward']['alpha_progress']
        lambda_E = config['reward']['lambda_energy']
        C_rr = config['vehicle']['rolling_resistance']
        m = config['vehicle']['mass']
        g = 9.81
        
        threshold = lambda_E * C_rr * m * g
        
        print(f"\n  Cruise condition check:")
        print(f"    α = {alpha}")
        print(f"    threshold = {threshold:.4f}")
        
        if alpha > threshold:
            print(f"  ✓ Non-zero cruise condition satisfied (α > threshold)")
        else:
            print(f"  ✗ WARNING: Cruise condition not satisfied!")
            print(f"    Increase alpha_progress or decrease lambda_energy")
        
        return True
        
    except Exception as e:
        print(f"✗ Config error: {e}")
        return False


def test_environment():
    """Test environment creation."""
    from environment import CARLAEnv
    from utils import load_config
    
    print("\nTesting environment creation...")
    
    try:
        config_path = Path(__file__).parent.parent / 'config' / 'config.yaml'
        config = load_config(str(config_path))
        
        print("  Creating environment (this may take a moment)...")
        env = CARLAEnv(config)
        
        print(f"✓ Environment created successfully")
        print(f"  Observation space: {env.observation_space}")
        print(f"  Action space: {env.action_space}")
        
        print("\n  Testing reset...")
        obs, info = env.reset()
        print(f"✓ Reset successful")
        print(f"  Image shape: {obs['image'].shape}")
        print(f"  Scalar shape: {obs['scalar'].shape}")
        
        print("\n  Testing step...")
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        print(f"✓ Step successful")
        print(f"  Reward: {reward:.2f}")
        print(f"  Info keys: {list(info.keys())}")
        
        env.close()
        print(f"\n✓ Environment test passed!\n")
        
        return True
        
    except Exception as e:
        print(f"✗ Environment error: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests."""
    print("="*60)
    print("CARLA SAC Environment Test Suite")
    print("="*60 + "\n")
    
    tests = [
        ("Imports", test_imports),
        ("CARLA Connection", test_carla_connection),
        ("Configuration", test_config),
        ("Environment", test_environment)
    ]
    
    results = []
    
    for name, test_func in tests:
        try:
            result = test_func()
            results.append((name, result))
        except Exception as e:
            print(f"\n✗ {name} test failed with exception: {e}")
            results.append((name, False))
        
        print()
    
    # Summary
    print("="*60)
    print("Test Summary")
    print("="*60)
    
    for name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{name:.<40} {status}")
    
    all_passed = all(result for _, result in results)
    
    if all_passed:
        print("\n✓ All tests passed! Ready to train.")
        print("\nNext steps:")
        print("  cd src")
        print("  python train.py")
    else:
        print("\n✗ Some tests failed. Please fix issues before training.")
    
    print("="*60)
    
    return 0 if all_passed else 1


if __name__ == '__main__':
    sys.exit(main())
