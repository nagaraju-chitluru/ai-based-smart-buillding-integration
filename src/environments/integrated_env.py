"""
Integrated smart building environment combining all systems.
"""

import gymnasium as gym
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from gymnasium import spaces
import logging

from .occupancy_env import OccupancyMonitoringEnv
from .energy_env import EnergyOptimizationEnv
from .security_env import SecurityMonitoringEnv

logger = logging.getLogger(__name__)


class IntegratedBuildingEnv(gym.Env):
    """
    Integrated environment combining occupancy monitoring, energy optimization,
    and security monitoring into a unified smart building system.
    """
    
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}
    
    def __init__(self, data: pd.DataFrame, config: Optional[Dict] = None):
        super().__init__()
        
        self.config = config or {}
        self.data = data.copy()
        self.current_step = 0
        self.max_steps = len(data) - 1
        
        # Initialize sub-environments
        self.occupancy_env = OccupancyMonitoringEnv(data, config.get('occupancy', {}))
        self.energy_env = EnergyOptimizationEnv(data, config.get('energy', {}))
        self.security_env = SecurityMonitoringEnv(data, config.get('security', {}))
        
        # Integration parameters
        self.integration_weights = self.config.get('integration_weights', {
            'occupancy': 0.3,
            'energy': 0.4,
            'security': 0.3
        })
        
        # Define observation space (combined from all sub-environments)
        self.observation_space = self._define_observation_space()
        
        # Define action space (combined actions from all sub-environments)
        self.action_space = self._define_action_space()
        
        # Initialize state
        self.reset()
    
    def _define_observation_space(self) -> spaces.Space:
        """Define the combined observation space."""
        # Get observation spaces from sub-environments
        occupancy_obs_shape = self.occupancy_env.observation_space.shape[0]
        energy_obs_shape = self.energy_env.observation_space.shape[0]
        security_obs_shape = self.security_env.observation_space.shape[0]
        
        # Combined observation space
        total_obs_shape = occupancy_obs_shape + energy_obs_shape + security_obs_shape
        obs_low = np.full(total_obs_shape, -np.inf)
        obs_high = np.full(total_obs_shape, np.inf)
        
        return spaces.Box(
            low=obs_low,
            high=obs_high,
            dtype=np.float32
        )
    
    def _define_action_space(self) -> spaces.Space:
        """Define the combined action space."""
        # Get action spaces from sub-environments
        occupancy_action_shape = 1  # Binary occupancy prediction
        energy_action_shape = 4     # [hvac_setpoint, lighting_level, hvac_mode, lighting_mode]
        security_action_shape = 4   # [alert_level, access_control, camera_activation, lockdown_status]
        
        # Combined action space
        total_action_shape = occupancy_action_shape + energy_action_shape + security_action_shape
        
        # Use the most restrictive bounds
        action_low = np.concatenate([
            np.array([0.0]),  # occupancy action (discrete 0 or 1)
            self.energy_env.action_space.low,
            self.security_env.action_space.low
        ])
        
        action_high = np.concatenate([
            np.array([1.0]),  # occupancy action (discrete 0 or 1)
            self.energy_env.action_space.high,
            self.security_env.action_space.high
        ])
        
        return spaces.Box(
            low=action_low,
            high=action_high,
            dtype=np.float32
        )
    
    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        """Reset the environment to initial state."""
        super().reset(seed=seed)
        
        self.current_step = 0
        self.episode_rewards = []
        self.sub_environment_rewards = {
            'occupancy': [],
            'energy': [],
            'security': []
        }
        
        # Reset sub-environments
        self.occupancy_env.reset(seed=seed)
        self.energy_env.reset(seed=seed)
        self.security_env.reset(seed=seed)
        
        # Get initial observation
        observation = self._get_observation()
        info = self._get_info()
        
        return observation, info
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """Execute one step in the integrated environment."""
        # Parse combined action
        occupancy_action = int(action[0])
        energy_action = action[1:5]  # 4 energy actions
        security_action = action[5:9]  # 4 security actions
        
        # Execute actions in sub-environments
        occupancy_obs, occupancy_reward, _, _, occupancy_info = self.occupancy_env.step(occupancy_action)
        energy_obs, energy_reward, _, _, energy_info = self.energy_env.step(energy_action)
        security_obs, security_reward, _, _, security_info = self.security_env.step(security_action)
        
        # Store sub-environment rewards
        self.sub_environment_rewards['occupancy'].append(occupancy_reward)
        self.sub_environment_rewards['energy'].append(energy_reward)
        self.sub_environment_rewards['security'].append(security_reward)
        
        # Calculate integrated reward
        integrated_reward = self._calculate_integrated_reward(
            occupancy_reward, energy_reward, security_reward
        )
        self.episode_rewards.append(integrated_reward)
        
        # Move to next step
        self.current_step += 1
        
        # Check if episode is done
        terminated = self.current_step >= self.max_steps
        truncated = False
        
        # Get next observation
        if not terminated:
            next_obs = self._get_observation()
        else:
            next_obs = self._get_observation()
        
        info = self._get_info()
        
        return next_obs, integrated_reward, terminated, truncated, info
    
    def _get_observation(self) -> np.ndarray:
        """Get combined observation from all sub-environments."""
        # Get observations from sub-environments
        occupancy_obs = self.occupancy_env._get_observation()
        energy_obs = self.energy_env._get_observation()
        security_obs = self.security_env._get_observation()
        
        # Combine observations
        combined_obs = np.concatenate([occupancy_obs, energy_obs, security_obs])
        
        return combined_obs
    
    def _calculate_integrated_reward(self, occupancy_reward: float, 
                                   energy_reward: float, security_reward: float) -> float:
        """Calculate integrated reward from sub-environment rewards."""
        # Weighted combination of sub-environment rewards
        integrated_reward = (
            occupancy_reward * self.integration_weights['occupancy'] +
            energy_reward * self.integration_weights['energy'] +
            security_reward * self.integration_weights['security']
        )
        
        # Add integration bonus for coordinated actions
        integration_bonus = self._calculate_integration_bonus()
        integrated_reward += integration_bonus
        
        return integrated_reward
    
    def _calculate_integration_bonus(self) -> float:
        """Calculate bonus for well-coordinated actions across systems."""
        bonus = 0.0
        
        # Check if occupancy and energy systems are coordinated
        if (self.energy_env.system_state['hvac_mode'] == 1 and  # Auto mode
            self.occupancy_env.current_step > 0 and
            len(self.occupancy_env.predictions) > 0):
            
            # Bonus for energy system responding to occupancy predictions
            recent_occupancy = self.occupancy_env.predictions[-1] if self.occupancy_env.predictions else 0
            if recent_occupancy == 0:  # Unoccupied
                # Bonus for reducing energy when unoccupied
                if self.energy_env.system_state['lighting_level'] < 0.5:
                    bonus += 0.1
        
        # Check if security and occupancy systems are coordinated
        if (self.security_env.system_state['alert_level'] > 1.0 and  # High alert
            len(self.occupancy_env.predictions) > 0):
            
            recent_occupancy = self.occupancy_env.predictions[-1] if self.occupancy_env.predictions else 0
            if recent_occupancy == 0:  # Unoccupied during high alert
                bonus += 0.2  # Bonus for detecting unoccupied building during security alert
        
        # Check if energy and security systems are coordinated
        if (self.security_env.system_state['lockdown_status'] > 0.5 and  # Lockdown
            self.energy_env.system_state['hvac_mode'] == 0):  # HVAC off
            bonus += 0.15  # Bonus for energy conservation during lockdown
        
        return bonus
    
    def _get_info(self) -> Dict:
        """Get combined information from all sub-environments."""
        # Get info from sub-environments
        occupancy_info = self.occupancy_env._get_info()
        energy_info = self.energy_env._get_info()
        security_info = self.security_env._get_info()
        
        # Combine information
        combined_info = {
            'step': self.current_step,
            'total_steps': self.max_steps,
            'episode_reward': sum(self.episode_rewards) if self.episode_rewards else 0.0,
            'sub_environment_rewards': {
                'occupancy': sum(self.sub_environment_rewards['occupancy']),
                'energy': sum(self.sub_environment_rewards['energy']),
                'security': sum(self.sub_environment_rewards['security'])
            },
            'occupancy_metrics': self.occupancy_env.get_metrics(),
            'energy_metrics': self.energy_env.get_metrics(),
            'security_metrics': self.security_env.get_metrics(),
            'integration_weights': self.integration_weights
        }
        
        return combined_info
    
    def render(self, mode: str = "human") -> Optional[np.ndarray]:
        """Render the integrated environment."""
        if mode == "human":
            print("=" * 50)
            print("INTEGRATED SMART BUILDING SYSTEM")
            print("=" * 50)
            print(f"Step: {self.current_step}/{self.max_steps}")
            print(f"Integrated Episode Reward: {sum(self.episode_rewards):.2f}")
            print()
            
            # Render sub-environments
            print("OCCUPANCY MONITORING:")
            self.occupancy_env.render(mode="human")
            print()
            
            print("ENERGY OPTIMIZATION:")
            self.energy_env.render(mode="human")
            print()
            
            print("SECURITY MONITORING:")
            self.security_env.render(mode="human")
            print()
            
            # Show integration metrics
            print("INTEGRATION METRICS:")
            print(f"Occupancy Weight: {self.integration_weights['occupancy']}")
            print(f"Energy Weight: {self.integration_weights['energy']}")
            print(f"Security Weight: {self.integration_weights['security']}")
            print("=" * 50)
        
        elif mode == "rgb_array":
            # Return a simple visualization as numpy array
            return np.zeros((100, 100, 3), dtype=np.uint8)
    
    def close(self):
        """Clean up resources."""
        self.occupancy_env.close()
        self.energy_env.close()
        self.security_env.close()
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get comprehensive performance metrics for the integrated system."""
        metrics = {
            'integrated_metrics': {
                'episode_reward': sum(self.episode_rewards),
                'avg_reward_per_step': np.mean(self.episode_rewards) if self.episode_rewards else 0,
                'total_steps': self.current_step
            },
            'sub_system_metrics': {
                'occupancy': self.occupancy_env.get_metrics(),
                'energy': self.energy_env.get_metrics(),
                'security': self.security_env.get_metrics()
            },
            'integration_metrics': {
                'weights': self.integration_weights,
                'sub_system_rewards': {
                    'occupancy': sum(self.sub_environment_rewards['occupancy']),
                    'energy': sum(self.sub_environment_rewards['energy']),
                    'security': sum(self.sub_environment_rewards['security'])
                }
            }
        }
        
        return metrics
    
    def set_integration_weights(self, weights: Dict[str, float]) -> None:
        """Update integration weights for sub-systems."""
        self.integration_weights.update(weights)
        logger.info(f"Updated integration weights: {self.integration_weights}")
    
    def get_system_status(self) -> Dict[str, Any]:
        """Get current status of all sub-systems."""
        return {
            'occupancy_status': {
                'current_prediction': self.occupancy_env.predictions[-1] if self.occupancy_env.predictions else None,
                'accuracy': self.occupancy_env._calculate_accuracy()
            },
            'energy_status': {
                'system_state': self.energy_env.system_state,
                'current_consumption': self.energy_env.energy_consumption[-1] if self.energy_env.energy_consumption else None
            },
            'security_status': {
                'system_state': self.security_env.system_state,
                'current_risk': self.security_env.security_events[-1]['overall_risk'] if self.security_env.security_events else None
            }
        }

