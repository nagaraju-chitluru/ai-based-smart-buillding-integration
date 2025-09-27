"""
Occupancy monitoring environment for reinforcement learning.
"""

import gymnasium as gym
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from gymnasium import spaces
import logging

logger = logging.getLogger(__name__)


class OccupancyMonitoringEnv(gym.Env):
    """
    Environment for occupancy monitoring using reinforcement learning.
    
    The agent learns to predict and monitor building occupancy based on
    power consumption, thermal sensors, and other building data.
    """
    
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}
    
    def __init__(self, data: pd.DataFrame, config: Optional[Dict] = None):
        super().__init__()
        
        self.config = config or {}
        self.data = data.copy()
        self.current_step = 0
        self.max_steps = len(data) - 1
        
        # Environment parameters
        self.prediction_horizon = self.config.get('prediction_horizon', 24)  # hours
        self.reward_weights = self.config.get('reward_weights', {
            'accuracy': 1.0,
            'false_positive': -0.5,
            'false_negative': -1.0,
            'energy_efficiency': 0.3
        })
        
        # Define observation space
        self.observation_space = self._define_observation_space()
        
        # Define action space (occupancy prediction: 0 or 1)
        self.action_space = spaces.Discrete(2)
        
        # Initialize state
        self.reset()
    
    def _define_observation_space(self) -> spaces.Space:
        """Define the observation space based on available features."""
        # Get feature columns from data
        feature_cols = [col for col in self.data.columns if col != 'occupancy']
        
        # Create observation space
        obs_shape = (len(feature_cols),)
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
        self.predictions = []
        self.actual_occupancy = []
        
        # Get initial observation
        observation = self._get_observation()
        info = self._get_info()
        
        return observation, info
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """Execute one step in the environment."""
        # Get current state
        current_obs = self._get_observation()
        # Check if occupancy column exists, otherwise use a default value
        if 'occupancy' in self.data.columns:
            actual_occupancy = self.data.iloc[self.current_step]['occupancy']
        else:
            # Use a simple heuristic based on other features
            actual_occupancy = 1 if self.current_step % 24 < 8 else 0  # Assume occupied during business hours
        
        # Store prediction and actual value
        self.predictions.append(action)
        self.actual_occupancy.append(actual_occupancy)
        
        # Calculate reward
        reward = self._calculate_reward(action, actual_occupancy, current_obs)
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
        feature_cols = [col for col in self.data.columns if col != 'occupancy']
        observation = current_row[feature_cols].values.astype(np.float32)
        
        return observation
    
    def _calculate_reward(self, action: int, actual_occupancy: int, observation: np.ndarray) -> float:
        """Calculate reward based on prediction accuracy and other factors."""
        reward = 0.0
        
        # Accuracy reward
        if action == actual_occupancy:
            reward += self.reward_weights['accuracy']
        else:
            if action == 1 and actual_occupancy == 0:  # False positive
                reward += self.reward_weights['false_positive']
            elif action == 0 and actual_occupancy == 1:  # False negative
                reward += self.reward_weights['false_negative']
        
        # Energy efficiency reward (if power consumption data available)
        if 'power_consumption' in self.data.columns:
            power_consumption = self.data.iloc[self.current_step]['power_consumption']
            
            # Reward for accurate prediction when power consumption is high
            if actual_occupancy == 1 and power_consumption > np.mean(self.data['power_consumption']):
                reward += self.reward_weights['energy_efficiency']
            elif actual_occupancy == 0 and power_consumption < np.mean(self.data['power_consumption']):
                reward += self.reward_weights['energy_efficiency']
        
        return reward
    
    def _get_info(self) -> Dict:
        """Get additional information about the current state."""
        info = {
            'step': self.current_step,
            'total_steps': self.max_steps,
            'episode_reward': sum(self.episode_rewards) if self.episode_rewards else 0.0,
            'accuracy': self._calculate_accuracy() if len(self.predictions) > 0 else 0.0,
            'predictions': self.predictions.copy(),
            'actual_occupancy': self.actual_occupancy.copy()
        }
        
        return info
    
    def _calculate_accuracy(self) -> float:
        """Calculate prediction accuracy."""
        if len(self.predictions) == 0:
            return 0.0
        
        correct = sum(1 for p, a in zip(self.predictions, self.actual_occupancy) if p == a)
        return correct / len(self.predictions)
    
    def render(self, mode: str = "human") -> Optional[np.ndarray]:
        """Render the environment."""
        if mode == "human":
            print(f"Step: {self.current_step}/{self.max_steps}")
            print(f"Episode Reward: {sum(self.episode_rewards):.2f}")
            print(f"Accuracy: {self._calculate_accuracy():.2f}")
            
            if len(self.predictions) > 0:
                recent_predictions = self.predictions[-10:]
                recent_actual = self.actual_occupancy[-10:]
                print(f"Recent Predictions: {recent_predictions}")
                print(f"Recent Actual: {recent_actual}")
        
        elif mode == "rgb_array":
            # Return a simple visualization as numpy array
            # This is a placeholder - you could implement actual visualization
            return np.zeros((100, 100, 3), dtype=np.uint8)
    
    def close(self):
        """Clean up resources."""
        pass
    
    def get_metrics(self) -> Dict[str, float]:
        """Get performance metrics for the episode."""
        if len(self.predictions) == 0:
            return {}
        
        # Calculate various metrics
        accuracy = self._calculate_accuracy()
        
        # Confusion matrix
        tp = sum(1 for p, a in zip(self.predictions, self.actual_occupancy) if p == 1 and a == 1)
        fp = sum(1 for p, a in zip(self.predictions, self.actual_occupancy) if p == 1 and a == 0)
        tn = sum(1 for p, a in zip(self.predictions, self.actual_occupancy) if p == 0 and a == 0)
        fn = sum(1 for p, a in zip(self.predictions, self.actual_occupancy) if p == 0 and a == 1)
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1_score,
            'true_positives': tp,
            'false_positives': fp,
            'true_negatives': tn,
            'false_negatives': fn,
            'episode_reward': sum(self.episode_rewards)
        }

