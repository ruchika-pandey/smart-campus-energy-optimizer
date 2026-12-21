# rl_agent/env.py
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
import os

# Try importing your Digital Twin. If it's not ready, it falls back to synthetic.
try:
    from digital_twin.building_sim import BuildingSimulator
    HAS_DIGITAL_TWIN = True
except ImportError:
    HAS_DIGITAL_TWIN = False
    print("Warning: digital_twin.building_sim not found. Using synthetic data fallback.")

class CampusEnergyEnv(gym.Env):
    """
    Smart Campus Energy Digital Twin Environment.
    Agent controls HVAC setpoint to minimize energy while maintaining comfort.
    """

    def __init__(self, max_steps: int = 168):
        super().__init__()

        # Action space: HVAC setpoint adjustment (-1 to +1)
        self.action_space = spaces.Box(
            low=np.array([-1.0], dtype=np.float32),
            high=np.array([1.0], dtype=np.float32),
            dtype=np.float32
        )

        # Observation: [indoor_temp, outdoor_temp, occupancy, hour_sin, hour_cos, last_energy]
        self.observation_space = spaces.Box(
            low=np.array([15.0, 10.0, 0.0, -1.0, -1.0, 0.0], dtype=np.float32),
            high=np.array([35.0, 45.0, 1.0, 1.0, 1.0, 500.0], dtype=np.float32),
            dtype=np.float32
        )

        self.max_steps = max_steps
        self.current_step = 0
        self.indoor_temp = 24.0
        self.setpoint = 24.0
        self.energy_consumed = 0.0

        if HAS_DIGITAL_TWIN:
            data_path = "data/processed/master_dataset.csv"
            if os.path.exists(data_path):
                self.sim = BuildingSimulator(data_path)
            else:
                print(f"Data file {data_path} not found. Using synthetic.")
                self.data = self._generate_synthetic_data(max_steps)
        else:
            self.data = self._generate_synthetic_data(max_steps)

    def _generate_synthetic_data(self, n: int):
        """Fallback synthetic data for testing."""
        np.random.seed(42)
        hours = np.arange(n) % 24
        outdoor_temp = 28 + 8 * np.sin(2 * np.pi * (hours - 6) / 24) + np.random.randn(n) * 1.5
        
        # Random occupancy fluctuations
        occupancy = ((hours >= 8) & (hours <= 18)).astype(float)
        noise = np.random.choice([0, 1], size=n, p=[0.3, 0.7]) 
        occupancy = occupancy * noise
        
        return pd.DataFrame({
            "outdoor_temp": outdoor_temp,
            "occupancy": occupancy,
            "hour": hours
        })

    def _get_obs(self):
        if HAS_DIGITAL_TWIN and hasattr(self, 'sim'):
            outdoor_temp = 30.0 # self.sim.get_outdoor_temp()
            occupancy = 1.0     # self.sim.get_occupancy()
            hour = self.current_step % 24
        else:
            row = self.data.iloc[self.current_step % len(self.data)]
            outdoor_temp = row["outdoor_temp"]
            occupancy = row["occupancy"]
            hour = row["hour"]

        return np.array([
            self.indoor_temp,
            outdoor_temp,
            occupancy,
            np.sin(2 * np.pi * hour / 24),
            np.cos(2 * np.pi * hour / 24),
            self.energy_consumed
        ], dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.indoor_temp = 24.0
        self.setpoint = 24.0
        self.energy_consumed = 0.0
        
        if HAS_DIGITAL_TWIN and hasattr(self, 'sim'):
            # self.sim.reset()
            pass
            
        return self._get_obs(), {}

    def step(self, action):
        if HAS_DIGITAL_TWIN and hasattr(self, 'sim'):
            outdoor_temp = 30.0 # self.sim.get_outdoor_temp()
            occupancy = 1.0     # self.sim.get_occupancy()
        else:
            row = self.data.iloc[self.current_step % len(self.data)]
            outdoor_temp = row["outdoor_temp"]
            occupancy = row["occupancy"]

        # Apply action: adjust setpoint (±1°C), clip to [20, 28]
        delta_setpoint = float(action[0]) * 1.0
        self.setpoint = np.clip(self.setpoint + delta_setpoint, 20.0, 28.0)

        # --- SIMULATE NEXT STATE & ENERGY ---
        if HAS_DIGITAL_TWIN and hasattr(self, 'sim'):
            thermal_drift = 0.05 * (outdoor_temp - self.indoor_temp)
            hvac_effect = 0.3 * (self.setpoint - self.indoor_temp) if occupancy > 0 else 0.0
            self.indoor_temp += thermal_drift + hvac_effect
            
            base_energy = 0.5 * abs(self.setpoint - outdoor_temp) if occupancy > 0 else 0.0
            hour = self.current_step % 24
            price_multiplier = 2.0 if (14 <= hour <= 20) else 1.0 # Peak hours: 2 PM - 8 PM
            self.energy_consumed = base_energy * price_multiplier
        else:
            # Synthetic physics fallback
            thermal_drift = 0.05 * (outdoor_temp - self.indoor_temp)
            hvac_effect = 0.3 * (self.setpoint - self.indoor_temp) if occupancy > 0 else 0.0
            self.indoor_temp += thermal_drift + hvac_effect
            
            base_energy = 0.5 * abs(self.setpoint - outdoor_temp) if occupancy > 0 else 0.0
            hour = self.current_step % 24
            price_multiplier = 2.0 if (14 <= hour <= 20) else 1.0
            self.energy_consumed = base_energy * price_multiplier

        # Reward: penalize energy + penalize comfort violation
        comfort_penalty = max(0.0, self.indoor_temp - 26.0) + max(0.0, 22.0 - self.indoor_temp)
        reward = -10.0 * self.energy_consumed - 2.0 * comfort_penalty

        self.current_step += 1
        terminated = self.current_step >= self.max_steps
        truncated = False

        return self._get_obs(), reward, terminated, truncated, {
            "energy": self.energy_consumed,
            "indoor_temp": self.indoor_temp,
            "setpoint": self.setpoint
        }