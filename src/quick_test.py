# quick_test.py  — put this in src/ and run it first
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from utils.helpers import load_config

config = load_config('../config/config.yaml')

print("Step 1: Testing YOLO...")
import numpy as np
from environment.yolo_perception import YOLOPerception, PERCEPTION_DIM
perception = YOLOPerception(config)
dummy_frame = np.zeros((640, 640, 3), dtype=np.uint8)
vec = perception.process_frame(dummy_frame)
print(f"  ✓ YOLO output shape: {vec.shape}  (expected ({PERCEPTION_DIM},) = (20,))")

print("\nStep 2: Testing CARLA environment...")
from environment.carla_env import CARLAEnv
env = CARLAEnv(config)
obs, info = env.reset()
print(f"  ✓ Observation shape: {obs.shape}  (expected (26,))")
print(f"  ✓ Obs dtype: {obs.dtype}  (expected float32)")

print("\nStep 3: Testing one step...")
action = env.action_space.sample()
obs, reward, terminated, truncated, info = env.step(action)
print(f"  ✓ Step reward: {reward:.4f}")
print(f"  ✓ Obs shape after step: {obs.shape}")

print("\nStep 4: Testing policy...")
from agent.ppo_policy import create_ppo_policy_kwargs
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize, VecMonitor
from stable_baselines3.common.monitor import Monitor
env_wrapped = VecNormalize(VecMonitor(DummyVecEnv([lambda e=env: e])),
                           norm_obs=True, norm_reward=True)
policy_kwargs = create_ppo_policy_kwargs(features_dim=128)
model = PPO('MlpPolicy', env_wrapped, policy_kwargs=policy_kwargs, verbose=0)
print(f"  ✓ Policy created")
print(f"  ✓ Total parameters: {sum(p.numel() for p in model.policy.parameters()):,}")

print("\nAll checks passed — safe to run train.py")
env_wrapped.close()