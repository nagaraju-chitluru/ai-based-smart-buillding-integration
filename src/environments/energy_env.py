"""
Energy optimization environment for reinforcement learning.
"""

import gymnasium as gym
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from gymnasium import spaces
import logging

logger = logging.getLogger(__name__)


class EnergyOptimizationEnv(gym.Env):
    """
    Environment for energy optimization using reinforcement learning.
    
    The agent learns to optimize HVAC and lighting systems to minimize
    energy consumption while maintaining comfort levels.
    """
    
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}
    
    def __init__(self, data: pd.DataFrame, config: Optional[Dict] = None):
        super().__init__()
        
        self.config = config or {}
        self.data = data.copy()
        self.current_step = 0
        self.max_steps = len(data) - 1
        
        # Environment parameters
        self.comfort_temp_range = self.config.get('comfort_temp_range', (20, 24))  # Celsius
        self.comfort_humidity_range = self.config.get('comfort_humidity_range', (40, 60))  # Percentage
        self.max_energy_reduction = self.config.get('max_energy_reduction', 0.3)  # 30% max reduction
        
        # Reward weights
        self.reward_weights = self.config.get('reward_weights', {
            'energy_savings': 1.0,
            'comfort_penalty': -0.5,
            'occupancy_bonus': 0.3,
            'stability_bonus': 0.2
        })
        
        # Define observation space
        self.observation_space = self._define_observation_space()
        
        # Define action space (continuous actions for HVAC and lighting control)
        # Actions: [hvac_setpoint, lighting_level, hvac_mode, lighting_mode]
        self.action_space = spaces.Box(
            low=np.array([16.0, 0.0, 0.0, 0.0]),  # min temp, min lighting, modes
            high=np.array([28.0, 1.0, 2.0, 2.0]),  # max temp, max lighting, modes
            dtype=np.float32
        )
        
        # Initialize state
        self.reset()
    
    def _define_observation_space(self) -> spaces.Space:
        """Define the observation space based on available features."""
        # Get feature columns from data
        feature_cols = [col for col in self.data.columns if col != 'total_energy']
        
        # Add current system state
        obs_shape = (len(feature_cols) + 4,)  # +4 for current system state
        obs_low = np.full(obs_shape, -np.inf)
        obs_high = np.full(obs_shape, np.inf)
        
        return spaces.Box(
            low=obs_low,
            high=obs_high,
            dtype=np.float32
        )
    
    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        """Reset the environment to initial state."""
        super().reset(seed=seed)
        
        self.current_step = 0
        self.episode_rewards = []
        self.energy_consumption = []
        self.comfort_violations = []
        self.system_state = {
            'hvac_setpoint': 22.0,
            'lighting_level': 0.8,
            'hvac_mode': 1,  # 0: off, 1: auto, 2: manual
            'lighting_mode': 1  # 0: off, 1: auto, 2: manual
        }
        
        # Get initial observation
        observation = self._get_observation()
        info = self._get_info()
        
        return observation, info
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """Execute one step in the environment."""
        # Parse action
        hvac_setpoint, lighting_level, hvac_mode, lighting_mode = action
        
        # Update system state
        self.system_state['hvac_setpoint'] = np.clip(hvac_setpoint, 16.0, 28.0)
        self.system_state['lighting_level'] = np.clip(lighting_level, 0.0, 1.0)
        self.system_state['hvac_mode'] = int(np.clip(hvac_mode, 0, 2))
        self.system_state['lighting_mode'] = int(np.clip(lighting_mode, 0, 2))
        
        # Get current state
        current_obs = self._get_observation()
        current_data = self.data.iloc[self.current_step]
        
        # Calculate energy consumption based on actions
        energy_consumption = self._calculate_energy_consumption(current_data)
        self.energy_consumption.append(energy_consumption)
        
        # Calculate comfort violations
        comfort_violation = self._calculate_comfort_violation(current_data)
        self.comfort_violations.append(comfort_violation)
        
        # Calculate reward
        reward = self._calculate_reward(current_data, energy_consumption, comfort_violation)
        self.episode_rewards.append(reward)
        
        # Move to next step
        self.current_step += 1
        
        # Check if episode is done
        terminated = self.current_step >= self.max_steps
        truncated = False
        
        # Get next observation
        if not terminated:
            next_obs = self._get_observation()
        else:
            next_obs = current_obs
        
        info = self._get_info()
        
        return next_obs, reward, terminated, truncated, info
    
    def _get_observation(self) -> np.ndarray:
        """Get current observation."""
        if self.current_step >= len(self.data):
            return np.zeros(self.observation_space.shape, dtype=np.float32)
        
        # Get current row
        current_row = self.data.iloc[self.current_step]
        
        # Extract features (exclude target variable)
        feature_cols = [col for col in self.data.columns if col != 'total_energy']
        observation = current_row[feature_cols].values.astype(np.float32)
        
        # Add current system state
        system_state = np.array([
            self.system_state['hvac_setpoint'],
            self.system_state['lighting_level'],
            self.system_state['hvac_mode'],
            self.system_state['lighting_mode']
        ], dtype=np.float32)
        
        # Combine features and system state
        full_observation = np.concatenate([observation, system_state])
        
        return full_observation
    
    def _calculate_energy_consumption(self, current_data: pd.Series) -> float:
        """Calculate energy consumption based on current actions and conditions."""
        # Base energy consumption
        base_hvac = current_data.get('hvac_energy', 100.0)
        base_lighting = current_data.get('lighting_energy', 30.0)
        
        # Adjust based on actions
        hvac_efficiency = self._calculate_hvac_efficiency(current_data)
        lighting_efficiency = self._calculate_lighting_efficiency(current_data)
        
        # Calculate actual consumption
        hvac_consumption = base_hvac * hvac_efficiency
        lighting_consumption = base_lighting * lighting_efficiency * self.system_state['lighting_level']
        
        total_consumption = hvac_consumption + lighting_consumption
        
        return total_consumption
    
    def _calculate_hvac_efficiency(self, current_data: pd.Series) -> float:
        """Calculate HVAC efficiency based on setpoint and outdoor conditions."""
        outdoor_temp = current_data.get('outdoor_temp', 20.0)
        setpoint = self.system_state['hvac_setpoint']
        
        # Calculate temperature difference
        temp_diff = abs(outdoor_temp - setpoint)
        
        # Efficiency decreases with larger temperature differences
        efficiency = 1.0 - (temp_diff / 20.0) * 0.3  # Max 30% efficiency loss
        
        # Adjust based on HVAC mode
        if self.system_state['hvac_mode'] == 0:  # Off
            efficiency = 0.1
        elif self.system_state['hvac_mode'] == 2:  # Manual
            efficiency *= 0.8  # Manual mode is less efficient
        
        return np.clip(efficiency, 0.1, 1.0)
    
    def _calculate_lighting_efficiency(self, current_data: pd.Series) -> float:
        """Calculate lighting efficiency based on occupancy and time."""
        occupancy = current_data.get('occupancy', 0)
        hour = current_data.index.hour if hasattr(current_data.index, 'hour') else 12
        
        # Base efficiency
        efficiency = 1.0
        
        # Adjust based on occupancy
        if occupancy == 0:
            efficiency *= 0.3  # Reduce lighting when unoccupied
        
        # Adjust based on time of day
        if 6 <= hour <= 18:  # Daylight hours
            efficiency *= 0.7  # Natural light available
        
        # Adjust based on lighting mode
        if self.system_state['lighting_mode'] == 0:  # Off
            efficiency = 0.1
        elif self.system_state['lighting_mode'] == 2:  # Manual
            efficiency *= 0.9  # Manual mode slightly less efficient
        
        return np.clip(efficiency, 0.1, 1.0)
    
    def _calculate_comfort_violation(self, current_data: pd.Series) -> float:
        """Calculate comfort violation penalty."""
        violation = 0.0
        
        # Temperature comfort
        if 'outdoor_temp' in current_data:
            temp = current_data['outdoor_temp']
            if temp < self.comfort_temp_range[0]:
                violation += (self.comfort_temp_range[0] - temp) * 0.1
            elif temp > self.comfort_temp_range[1]:
                violation += (temp - self.comfort_temp_range[1]) * 0.1
        
        # Humidity comfort
        if 'humidity' in current_data:
            humidity = current_data['humidity']
            if humidity < self.comfort_humidity_range[0]:
                violation += (self.comfort_humidity_range[0] - humidity) * 0.01
            elif humidity > self.comfort_humidity_range[1]:
                violation += (humidity - self.comfort_humidity_range[1]) * 0.01
        
        # Occupancy-based comfort
        if current_data.get('occupancy', 0) == 1:
            violation *= 2.0  # Double penalty when occupied
        
        return violation
    
    def _calculate_reward(self, current_data: pd.Series, energy_consumption: float, comfort_violation: float) -> float:
        """Calculate reward based on energy savings and comfort."""
        reward = 0.0
        
        # Energy savings reward
        baseline_energy = current_data.get('total_energy', 150.0)
        energy_savings = (baseline_energy - energy_consumption) / baseline_energy
        reward += energy_savings * self.reward_weights['energy_savings']
        
        # Comfort penalty
        reward += -comfort_violation * self.reward_weights['comfort_penalty']
        
        # Occupancy bonus
        if current_data.get('occupancy', 0) == 1:
            reward += self.reward_weights['occupancy_bonus']
        
        # Stability bonus (reward for consistent actions)
        if len(self.energy_consumption) > 1:
            energy_std = np.std(self.energy_consumption[-10:]) if len(self.energy_consumption) >= 10 else np.std(self.energy_consumption)
            stability_bonus = max(0, 1.0 - energy_std / 50.0)  # Normalize by expected std
            reward += stability_bonus * self.reward_weights['stability_bonus']
        
        return reward
    
    def _get_info(self) -> Dict:
        """Get additional information about the current state."""
        info = {
            'step': self.current_step,
            'total_steps': self.max_steps,
            'episode_reward': sum(self.episode_rewards) if self.episode_rewards else 0.0,
            'total_energy_consumed': sum(self.energy_consumption) if self.energy_consumption else 0.0,
            'avg_comfort_violation': np.mean(self.comfort_violations) if self.comfort_violations else 0.0,
            'system_state': self.system_state.copy(),
            'energy_consumption': self.energy_consumption.copy(),
            'comfort_violations': self.comfort_violations.copy()
        }
        
        return info
    
    def render(self, mode: str = "human") -> Optional[np.ndarray]:
        """Render the environment."""
        if mode == "human":
            print(f"Step: {self.current_step}/{self.max_steps}")
            print(f"Episode Reward: {sum(self.episode_rewards):.2f}")
            print(f"Total Energy: {sum(self.energy_consumption):.2f}")
            print(f"Avg Comfort Violation: {np.mean(self.comfort_violations):.2f}")
            print(f"System State: {self.system_state}")
        
        elif mode == "rgb_array":
            # Return a simple visualization as numpy array
            return np.zeros((100, 100, 3), dtype=np.uint8)
    
    def close(self):
        """Clean up resources."""
        pass
    
    def get_metrics(self) -> Dict[str, float]:
        """Get performance metrics for the episode."""
        if len(self.energy_consumption) == 0:
            return {}
        
        # Calculate energy savings
        if 'total_energy' in self.data.columns:
            baseline_energy = self.data['total_energy'].mean()
        else:
            baseline_energy = 100.0  # Default baseline
        actual_energy = np.mean(self.energy_consumption)
        energy_savings = (baseline_energy - actual_energy) / baseline_energy
        
        # Calculate comfort metrics
        avg_comfort_violation = np.mean(self.comfort_violations)
        comfort_score = max(0, 100 - avg_comfort_violation * 10)
        
        # Calculate efficiency metrics
        energy_efficiency = actual_energy / baseline_energy
        
        return {
            'energy_savings': energy_savings,
            'comfort_score': comfort_score,
            'energy_efficiency': energy_efficiency,
            'total_energy_consumed': sum(self.energy_consumption),
            'avg_comfort_violation': avg_comfort_violation,
            'episode_reward': sum(self.episode_rewards)
        }

