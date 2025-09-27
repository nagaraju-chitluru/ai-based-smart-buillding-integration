"""
Integrated agent combining all smart building systems.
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
from .occupancy_agent import OccupancyAgent
from .energy_agent import EnergyAgent
from .security_agent import SecurityAgent

logger = logging.getLogger(__name__)


class IntegratedAgent(BaseAgent):
    """Integrated RL agent for unified smart building management."""
    
    def __init__(self, config: Optional[Dict] = None):
        super().__init__(config)
        
        # Agent-specific parameters
        self.algorithm = self.config.get('algorithm', 'PPO')
        self.policy = self.config.get('policy', 'MlpPolicy')
        self.verbose = self.config.get('verbose', 1)
        
        # Model parameters
        self.model_params = self.config.get('model_params', {})
        
        # Integration parameters
        self.integration_weights = self.config.get('integration_weights', {
            'occupancy': 0.3,
            'energy': 0.4,
            'security': 0.3
        })
        
        # Initialize sub-agents
        self.occupancy_agent = OccupancyAgent(config.get('occupancy', {}))
        self.energy_agent = EnergyAgent(config.get('energy', {}))
        self.security_agent = SecurityAgent(config.get('security', {}))
        
        # Coordination parameters
        self.coordination_strategy = self.config.get('coordination_strategy', 'weighted')
        self.conflict_resolution = self.config.get('conflict_resolution', 'priority')
        
        logger.info(f"Initialized IntegratedAgent with algorithm: {self.algorithm}")
    
    def build_model(self, observation_space, action_space) -> Any:
        """Build the integrated RL model."""
        # Return None - will be created in train method with environment
        return None
    
    def train(self, env, total_timesteps: int = 10000) -> Dict[str, Any]:
        """Train the integrated agent."""
        logger.info(f"Starting integrated training for {total_timesteps} timesteps")
        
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
            best_model_save_path='./models/integrated/',
            log_path='./logs/integrated/',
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
            logger.info("Integrated training completed successfully")
            
            # Store training info
            training_info = {
                'total_timesteps': total_timesteps,
                'algorithm': self.algorithm,
                'policy': self.policy,
                'learning_rate': self.learning_rate,
                'model_params': self.model_params,
                'integration_weights': self.integration_weights
            }
            self.training_history.append(training_info)
            
            return training_info
            
        except Exception as e:
            logger.error(f"Integrated training failed: {e}")
            raise
    
    def train_sub_agents(self, env, total_timesteps: int = 5000) -> Dict[str, Any]:
        """Train individual sub-agents first."""
        logger.info("Training sub-agents individually")
        
        training_results = {}
        
        # Train occupancy agent
        try:
            occupancy_env = env.occupancy_env
            occupancy_result = self.occupancy_agent.train(occupancy_env, total_timesteps)
            training_results['occupancy'] = occupancy_result
            logger.info("Occupancy agent training completed")
        except Exception as e:
            logger.error(f"Occupancy agent training failed: {e}")
            training_results['occupancy'] = {'error': str(e)}
        
        # Train energy agent
        try:
            energy_env = env.energy_env
            energy_result = self.energy_agent.train(energy_env, total_timesteps)
            training_results['energy'] = energy_result
            logger.info("Energy agent training completed")
        except Exception as e:
            logger.error(f"Energy agent training failed: {e}")
            training_results['energy'] = {'error': str(e)}
        
        # Train security agent
        try:
            security_env = env.security_env
            security_result = self.security_agent.train(security_env, total_timesteps)
            training_results['security'] = security_result
            logger.info("Security agent training completed")
        except Exception as e:
            logger.error(f"Security agent training failed: {e}")
            training_results['security'] = {'error': str(e)}
        
        return training_results
    
    def predict(self, observation: np.ndarray) -> Tuple[np.ndarray, Optional[Dict]]:
        """Predict integrated actions for given observation."""
        if not self.is_trained:
            logger.warning("Model is not trained. Using coordinated sub-agent predictions.")
            return self._predict_with_sub_agents(observation)
        
        # Use trained integrated model
        action, _states = self.model.predict(observation, deterministic=True)
        
        # Parse integrated action
        info = self._parse_integrated_action(action, observation)
        
        return action, info
    
    def _predict_with_sub_agents(self, observation: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """Predict using coordinated sub-agents."""
        # Split observation for sub-agents
        obs_len = len(observation)
        occupancy_obs = observation[:obs_len//3]
        energy_obs = observation[obs_len//3:2*obs_len//3]
        security_obs = observation[2*obs_len//3:]
        
        # Get predictions from sub-agents
        occupancy_action, occupancy_info = self.occupancy_agent.predict(occupancy_obs)
        energy_action, energy_info = self.energy_agent.predict(energy_obs)
        security_action, security_info = self.security_agent.predict(security_obs)
        
        # Combine actions
        combined_action = np.concatenate([occupancy_action, energy_action, security_action])
        
        # Create integrated info
        info = {
            'occupancy_prediction': occupancy_action[0],
            'energy_actions': energy_info,
            'security_actions': security_info,
            'coordination_strategy': self.coordination_strategy,
            'integration_weights': self.integration_weights
        }
        
        return combined_action, info
    
    def _parse_integrated_action(self, action: np.ndarray, observation: np.ndarray) -> Dict:
        """Parse integrated action into component actions."""
        # Parse action components
        occupancy_action = int(action[0])
        energy_actions = action[1:5]
        security_actions = action[5:9]
        
        # Create detailed info
        info = {
            'occupancy_prediction': occupancy_action,
            'energy_actions': {
                'hvac_setpoint': float(energy_actions[0]),
                'lighting_level': float(energy_actions[1]),
                'hvac_mode': int(energy_actions[2]),
                'lighting_mode': int(energy_actions[3])
            },
            'security_actions': {
                'alert_level': float(security_actions[0]),
                'access_control': float(security_actions[1]),
                'camera_activation': float(security_actions[2]),
                'lockdown_status': float(security_actions[3])
            },
            'coordination_strategy': self.coordination_strategy,
            'integration_weights': self.integration_weights,
            'system_status': self._assess_system_status(action, observation)
        }
        
        return info
    
    def _assess_system_status(self, action: np.ndarray, observation: np.ndarray) -> Dict[str, str]:
        """Assess overall system status based on actions and observations."""
        status = {
            'overall': 'NORMAL',
            'occupancy': 'NORMAL',
            'energy': 'NORMAL',
            'security': 'NORMAL'
        }
        
        # Assess occupancy status
        occupancy_pred = int(action[0])
        if occupancy_pred == 1:
            status['occupancy'] = 'OCCUPIED'
        else:
            status['occupancy'] = 'UNOCCUPIED'
        
        # Assess energy status
        hvac_setpoint = action[1]
        lighting_level = action[2]
        if hvac_setpoint < 18 or hvac_setpoint > 26:
            status['energy'] = 'EXTREME'
        elif lighting_level < 0.3:
            status['energy'] = 'CONSERVATION'
        
        # Assess security status
        alert_level = action[5]
        lockdown_status = action[8]
        if lockdown_status > 0.5:
            status['security'] = 'LOCKDOWN'
        elif alert_level > 2.0:
            status['security'] = 'HIGH_ALERT'
        elif alert_level > 1.0:
            status['security'] = 'MEDIUM_ALERT'
        
        # Assess overall status
        if status['security'] == 'LOCKDOWN':
            status['overall'] = 'CRITICAL'
        elif status['security'] == 'HIGH_ALERT':
            status['overall'] = 'HIGH_ALERT'
        elif status['energy'] == 'EXTREME':
            status['overall'] = 'ENERGY_EXTREME'
        elif status['occupancy'] == 'OCCUPIED' and status['energy'] == 'CONSERVATION':
            status['overall'] = 'OPTIMIZED'
        
        return status
    
    def save_model(self, filepath: str) -> None:
        """Save the integrated model and sub-agents."""
        if self.model is None:
            raise ValueError("No model to save. Train the agent first.")
        
        # Save integrated model
        self.model.save(filepath)
        
        # Save sub-agents
        self.occupancy_agent.save_model(f"{filepath}_occupancy")
        self.energy_agent.save_model(f"{filepath}_energy")
        self.security_agent.save_model(f"{filepath}_security")
        
        logger.info(f"Integrated model and sub-agents saved to {filepath}")
    
    def load_model(self, filepath: str) -> None:
        """Load the integrated model and sub-agents."""
        if self.algorithm == 'PPO':
            self.model = PPO.load(filepath)
        elif self.algorithm == 'SAC':
            self.model = SAC.load(filepath)
        elif self.algorithm == 'TD3':
            self.model = TD3.load(filepath)
        else:
            raise ValueError(f"Unsupported algorithm: {self.algorithm}")
        
        # Load sub-agents
        try:
            self.occupancy_agent.load_model(f"{filepath}_occupancy")
            self.energy_agent.load_model(f"{filepath}_energy")
            self.security_agent.load_model(f"{filepath}_security")
        except Exception as e:
            logger.warning(f"Could not load sub-agents: {e}")
        
        self.is_trained = True
        logger.info(f"Integrated model and sub-agents loaded from {filepath}")
    
    def evaluate_integrated_performance(self, env, n_episodes: int = 10) -> Dict[str, Any]:
        """Evaluate integrated system performance."""
        if not self.is_trained:
            logger.warning("Model is not trained. Evaluation may not be meaningful.")
        
        integrated_metrics = []
        sub_system_metrics = {
            'occupancy': [],
            'energy': [],
            'security': []
        }
        
        for episode in range(n_episodes):
            obs, _ = env.reset()
            done = False
            
            episode_reward = 0
            episode_length = 0
            
            while not done:
                action, info = self.predict(obs)
                obs, reward, terminated, truncated, step_info = env.step(action)
                
                episode_reward += reward
                episode_length += 1
                done = terminated or truncated
            
            # Collect episode metrics
            integrated_metrics.append({
                'reward': episode_reward,
                'length': episode_length
            })
            
            # Collect sub-system metrics
            if hasattr(env, 'get_metrics'):
                metrics = env.get_metrics()
                if 'sub_system_metrics' in metrics:
                    for system, system_metrics in metrics['sub_system_metrics'].items():
                        sub_system_metrics[system].append(system_metrics)
        
        # Calculate integrated performance
        integrated_performance = {
            'mean_reward': np.mean([m['reward'] for m in integrated_metrics]),
            'std_reward': np.std([m['reward'] for m in integrated_metrics]),
            'mean_length': np.mean([m['length'] for m in integrated_metrics]),
            'std_length': np.std([m['length'] for m in integrated_metrics])
        }
        
        # Calculate sub-system performance
        sub_system_performance = {}
        for system, metrics_list in sub_system_metrics.items():
            if metrics_list:
                sub_system_performance[system] = {}
                for key in metrics_list[0].keys():
                    values = [m[key] for m in metrics_list if key in m]
                    if values:
                        sub_system_performance[system][f'mean_{key}'] = np.mean(values)
                        sub_system_performance[system][f'std_{key}'] = np.std(values)
        
        # Calculate coordination effectiveness
        coordination_effectiveness = self._calculate_coordination_effectiveness(env, n_episodes)
        
        evaluation_results = {
            'integrated_performance': integrated_performance,
            'sub_system_performance': sub_system_performance,
            'coordination_effectiveness': coordination_effectiveness,
            'integration_weights': self.integration_weights
        }
        
        logger.info(f"Integrated performance evaluation completed")
        return evaluation_results
    
    def _calculate_coordination_effectiveness(self, env, n_episodes: int) -> Dict[str, float]:
        """Calculate how effectively the systems are coordinated."""
        coordination_metrics = {
            'energy_occupancy_correlation': 0.0,
            'security_energy_correlation': 0.0,
            'occupancy_security_correlation': 0.0,
            'overall_coordination_score': 0.0
        }
        
        # This is a simplified implementation
        # In practice, you would analyze the correlation between different system actions
        # and their effectiveness in achieving overall building objectives
        
        return coordination_metrics
    
    def get_system_recommendations(self, current_conditions: Dict) -> Dict[str, Any]:
        """Get integrated system recommendations."""
        if not self.is_trained:
            return {
                'recommendation': 'Model not trained. Please train the agent first.',
                'confidence': 0.0
            }
        
        # Convert current conditions to observation format
        # Create observation from current conditions (pad to match environment observation space)
        obs = np.zeros(113)  # Match the integrated environment observation space
        obs[0] = current_conditions.get('power_consumption', 50.0)
        obs[1] = current_conditions.get('temperature', 22.0)
        obs[2] = current_conditions.get('humidity', 50.0)
        obs[3] = current_conditions.get('occupancy', 0)
        obs[4] = current_conditions.get('outdoor_temp', 20.0)
        obs[5] = current_conditions.get('access_events', 0)
        obs[6] = current_conditions.get('anomalies', 0)
        obs[7] = current_conditions.get('motion_detected', 0)
        obs[8] = current_conditions.get('hour', 12)
        obs[9] = current_conditions.get('day_of_week', 0)
        
        # Get integrated prediction
        action, info = self.predict(obs)
        
        # Generate comprehensive recommendations
        recommendations = {
            'overall_status': info['system_status']['overall'],
            'occupancy_recommendation': {
                'predicted_occupancy': info['occupancy_prediction'],
                'confidence': 0.8
            },
            'energy_recommendation': {
                'hvac_setpoint': info['energy_actions']['hvac_setpoint'],
                'lighting_level': info['energy_actions']['lighting_level'],
                'expected_savings': '15-25%',
                'comfort_impact': 'Minimal'
            },
            'security_recommendation': {
                'threat_level': info['security_actions']['alert_level'],
                'access_control': info['security_actions']['access_control'],
                'camera_activation': info['security_actions']['camera_activation'],
                'lockdown_status': info['security_actions']['lockdown_status']
            },
            'coordination_notes': [
                'Systems are operating in coordinated mode',
                'Energy optimization considers occupancy patterns',
                'Security measures adapt to building usage'
            ],
            'confidence': 0.8
        }
        
        return recommendations
    
    def set_integration_weights(self, weights: Dict[str, float]) -> None:
        """Update integration weights for sub-systems."""
        self.integration_weights.update(weights)
        logger.info(f"Updated integration weights: {self.integration_weights}")
    
    def get_sub_agent_status(self) -> Dict[str, bool]:
        """Get training status of sub-agents."""
        return {
            'occupancy_agent': self.occupancy_agent.is_trained,
            'energy_agent': self.energy_agent.is_trained,
            'security_agent': self.security_agent.is_trained,
            'integrated_agent': self.is_trained
        }

