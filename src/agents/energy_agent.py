"""
Energy optimization agent using reinforcement learning.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
import logging
from stable_baselines3 import PPO, SAC, TD3
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnRewardThreshold
from stable_baselines3.common.monitor import Monitor
import torch

from .base_agent import BaseAgent

logger = logging.getLogger(__name__)


class EnergyAgent(BaseAgent):
    """RL agent for energy optimization and HVAC control."""
    
    def __init__(self, config: Optional[Dict] = None):
        super().__init__(config)
        
        # Agent-specific parameters
        self.algorithm = self.config.get('algorithm', 'SAC')  # SAC works well for continuous actions
        self.policy = self.config.get('policy', 'MlpPolicy')
        self.verbose = self.config.get('verbose', 1)
        
        # Model parameters
        self.model_params = self.config.get('model_params', {})
        
        # Energy optimization parameters
        self.energy_savings_target = self.config.get('energy_savings_target', 0.2)  # 20% savings
        self.comfort_penalty_weight = self.config.get('comfort_penalty_weight', 0.5)
        
        logger.info(f"Initialized EnergyAgent with algorithm: {self.algorithm}")
    
    def build_model(self, observation_space, action_space) -> Any:
        """Build the RL model."""
        # Return None - will be created in train method with environment
        return None
    
    def train(self, env, total_timesteps: int = 10000) -> Dict[str, Any]:
        """Train the energy optimization agent."""
        logger.info(f"Starting training for {total_timesteps} timesteps")
        
        # Build model if not already built
        if self.model is None:
            if self.algorithm == 'PPO':
                self.model = PPO(
                    self.policy,
                    env=env,
                    learning_rate=self.learning_rate,
                    verbose=self.verbose,
                    **self.model_params
                )
            elif self.algorithm == 'SAC':
                self.model = SAC(
                    self.policy,
                    env=env,
                    learning_rate=self.learning_rate,
                    verbose=self.verbose,
                    **self.model_params
                )
            elif self.algorithm == 'TD3':
                self.model = TD3(
                    self.policy,
                    env=env,
                    learning_rate=self.learning_rate,
                    verbose=self.verbose,
                    **self.model_params
                )
            else:
                raise ValueError(f"Unsupported algorithm: {self.algorithm}")
        
        # Create evaluation environment
        eval_env = Monitor(env)
        
        # Set up callbacks
        callbacks = []
        
        # Stop training if reward threshold is reached
        if self.config.get('reward_threshold'):
            stop_callback = StopTrainingOnRewardThreshold(
                reward_threshold=self.config['reward_threshold'],
                verbose=1
            )
            callbacks.append(stop_callback)
        
        # Evaluation callback
        eval_callback = EvalCallback(
            eval_env,
            best_model_save_path='./models/energy/',
            log_path='./logs/energy/',
            eval_freq=1000,
            deterministic=True,
            render=False,
            verbose=1
        )
        callbacks.append(eval_callback)
        
        # Train the model
        try:
            self.model.learn(
                total_timesteps=total_timesteps,
                callback=callbacks,
                progress_bar=True
            )
            self.is_trained = True
            logger.info("Training completed successfully")
            
            # Store training info
            training_info = {
                'total_timesteps': total_timesteps,
                'algorithm': self.algorithm,
                'policy': self.policy,
                'learning_rate': self.learning_rate,
                'model_params': self.model_params
            }
            self.training_history.append(training_info)
            
            return training_info
            
        except Exception as e:
            logger.error(f"Training failed: {e}")
            raise
    
    def predict(self, observation: np.ndarray) -> Tuple[np.ndarray, Optional[Dict]]:
        """Predict energy optimization actions for given observation."""
        if not self.is_trained:
            logger.warning("Model is not trained. Using random actions.")
            # Random actions within valid range
            action = np.random.uniform(
                low=self.model.action_space.low if self.model else np.array([16.0, 0.0, 0.0, 0.0]),
                high=self.model.action_space.high if self.model else np.array([28.0, 1.0, 2.0, 2.0])
            )
            return action, None
        
        # Use trained model for prediction
        action, _states = self.model.predict(observation, deterministic=True)
        
        # Add action interpretation
        info = {
            'hvac_setpoint': float(action[0]),
            'lighting_level': float(action[1]),
            'hvac_mode': int(action[2]),
            'lighting_mode': int(action[3])
        }
        
        return action, info
    
    def save_model(self, filepath: str) -> None:
        """Save the trained model."""
        if self.model is None:
            raise ValueError("No model to save. Train the agent first.")
        
        self.model.save(filepath)
        logger.info(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str) -> None:
        """Load a trained model."""
        if self.algorithm == 'PPO':
            self.model = PPO.load(filepath)
        elif self.algorithm == 'SAC':
            self.model = SAC.load(filepath)
        elif self.algorithm == 'TD3':
            self.model = TD3.load(filepath)
        else:
            raise ValueError(f"Unsupported algorithm: {self.algorithm}")
        
        self.is_trained = True
        logger.info(f"Model loaded from {filepath}")
    
    def evaluate_energy_efficiency(self, env, n_episodes: int = 10) -> Dict[str, float]:
        """Evaluate energy efficiency and savings."""
        if not self.is_trained:
            logger.warning("Model is not trained. Evaluation may not be meaningful.")
        
        energy_savings = []
        comfort_scores = []
        total_energy_consumed = []
        comfort_violations = []
        
        for episode in range(n_episodes):
            obs, _ = env.reset()
            done = False
            
            episode_energy = []
            episode_comfort = []
            
            while not done:
                action, _ = self.predict(obs)
                obs, reward, terminated, truncated, info = env.step(action)
                
                # Collect energy and comfort data
                if 'energy_consumption' in info:
                    episode_energy.append(info['energy_consumption'])
                if 'comfort_violation' in info:
                    episode_comfort.append(info['comfort_violation'])
                
                done = terminated or truncated
            
            # Calculate episode metrics
            if episode_energy:
                total_energy_consumed.append(sum(episode_energy))
                baseline_energy = env.data['total_energy'].mean() * len(episode_energy)
                savings = (baseline_energy - sum(episode_energy)) / baseline_energy
                energy_savings.append(savings)
            
            if episode_comfort:
                comfort_violations.append(np.mean(episode_comfort))
                comfort_score = max(0, 100 - np.mean(episode_comfort) * 10)
                comfort_scores.append(comfort_score)
        
        # Calculate average metrics
        metrics = {
            'energy_savings': np.mean(energy_savings),
            'comfort_score': np.mean(comfort_scores),
            'total_energy_consumed': np.mean(total_energy_consumed),
            'comfort_violations': np.mean(comfort_violations),
            'std_energy_savings': np.std(energy_savings),
            'std_comfort_score': np.std(comfort_scores)
        }
        
        logger.info(f"Energy efficiency evaluation metrics: {metrics}")
        return metrics
    
    def optimize_energy_consumption(self, observations: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """Optimize energy consumption for a sequence of observations."""
        if not self.is_trained:
            logger.warning("Model is not trained. Using random actions.")
            actions = np.random.uniform(
                low=self.model.action_space.low if self.model else np.array([16.0, 0.0, 0.0, 0.0]),
                high=self.model.action_space.high if self.model else np.array([28.0, 1.0, 2.0, 2.0]),
                size=(len(observations), 4)
            )
            return actions, {}
        
        actions = []
        action_info = []
        
        for obs in observations:
            action, info = self.predict(obs)
            actions.append(action)
            action_info.append(info)
        
        # Calculate optimization summary
        optimization_summary = {
            'avg_hvac_setpoint': np.mean([info['hvac_setpoint'] for info in action_info]),
            'avg_lighting_level': np.mean([info['lighting_level'] for info in action_info]),
            'hvac_mode_distribution': {
                'off': sum(1 for info in action_info if info['hvac_mode'] == 0),
                'auto': sum(1 for info in action_info if info['hvac_mode'] == 1),
                'manual': sum(1 for info in action_info if info['hvac_mode'] == 2)
            },
            'lighting_mode_distribution': {
                'off': sum(1 for info in action_info if info['lighting_mode'] == 0),
                'auto': sum(1 for info in action_info if info['lighting_mode'] == 1),
                'manual': sum(1 for info in action_info if info['lighting_mode'] == 2)
            }
        }
        
        return np.array(actions), optimization_summary
    
    def analyze_energy_patterns(self, env, n_episodes: int = 5) -> Dict[str, Any]:
        """Analyze energy consumption patterns and optimization strategies."""
        if not self.is_trained:
            logger.warning("Model is not trained. Analysis may not be meaningful.")
        
        patterns = {
            'hourly_energy_consumption': {},
            'occupancy_energy_correlation': [],
            'temperature_energy_correlation': [],
            'action_patterns': {
                'hvac_setpoints': [],
                'lighting_levels': [],
                'hvac_modes': [],
                'lighting_modes': []
            }
        }
        
        for episode in range(n_episodes):
            obs, _ = env.reset()
            done = False
            
            while not done:
                action, info = self.predict(obs)
                obs, reward, terminated, truncated, step_info = env.step(action)
                
                # Analyze energy patterns
                hour = step_info.get('hour', 12)
                if hour not in patterns['hourly_energy_consumption']:
                    patterns['hourly_energy_consumption'][hour] = []
                
                if 'energy_consumption' in step_info:
                    patterns['hourly_energy_consumption'][hour].append(step_info['energy_consumption'])
                
                # Analyze correlations
                if 'occupancy' in step_info and 'energy_consumption' in step_info:
                    patterns['occupancy_energy_correlation'].append(
                        (step_info['occupancy'], step_info['energy_consumption'])
                    )
                
                if 'outdoor_temp' in step_info and 'energy_consumption' in step_info:
                    patterns['temperature_energy_correlation'].append(
                        (step_info['outdoor_temp'], step_info['energy_consumption'])
                    )
                
                # Analyze action patterns
                patterns['action_patterns']['hvac_setpoints'].append(info['hvac_setpoint'])
                patterns['action_patterns']['lighting_levels'].append(info['lighting_level'])
                patterns['action_patterns']['hvac_modes'].append(info['hvac_mode'])
                patterns['action_patterns']['lighting_modes'].append(info['lighting_mode'])
                
                done = terminated or truncated
        
        # Calculate summary statistics
        for hour in patterns['hourly_energy_consumption']:
            data = patterns['hourly_energy_consumption'][hour]
            patterns['hourly_energy_consumption'][hour] = {
                'mean': np.mean(data),
                'std': np.std(data),
                'count': len(data)
            }
        
        # Calculate correlations
        if patterns['occupancy_energy_correlation']:
            occupancy, energy = zip(*patterns['occupancy_energy_correlation'])
            patterns['occupancy_energy_correlation'] = np.corrcoef(occupancy, energy)[0, 1]
        
        if patterns['temperature_energy_correlation']:
            temp, energy = zip(*patterns['temperature_energy_correlation'])
            patterns['temperature_energy_correlation'] = np.corrcoef(temp, energy)[0, 1]
        
        # Calculate action statistics
        for key in patterns['action_patterns']:
            data = patterns['action_patterns'][key]
            patterns['action_patterns'][key] = {
                'mean': np.mean(data),
                'std': np.std(data),
                'min': np.min(data),
                'max': np.max(data)
            }
        
        logger.info(f"Energy pattern analysis completed")
        return patterns
    
    def get_energy_recommendations(self, current_conditions: Dict) -> Dict[str, Any]:
        """Get energy optimization recommendations based on current conditions."""
        if not self.is_trained:
            return {
                'recommendation': 'Model not trained. Please train the agent first.',
                'confidence': 0.0
            }
        
        # Convert current conditions to observation format
        # This is a simplified version - actual implementation would depend on the observation space
        obs = np.array([
            current_conditions.get('outdoor_temp', 20.0),
            current_conditions.get('humidity', 50.0),
            current_conditions.get('occupancy', 0),
            current_conditions.get('hour', 12),
            current_conditions.get('day_of_week', 0)
        ])
        
        # Get prediction
        action, info = self.predict(obs)
        
        # Generate recommendations
        recommendations = {
            'hvac_setpoint': info['hvac_setpoint'],
            'lighting_level': info['lighting_level'],
            'hvac_mode': ['off', 'auto', 'manual'][info['hvac_mode']],
            'lighting_mode': ['off', 'auto', 'manual'][info['lighting_mode']],
            'expected_energy_savings': '15-25%',  # Placeholder
            'comfort_impact': 'Minimal',
            'confidence': 0.8  # Placeholder
        }
        
        return recommendations

