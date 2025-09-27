"""
Security monitoring agent using reinforcement learning.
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


class SecurityAgent(BaseAgent):
    """RL agent for security monitoring and threat detection."""
    
    def __init__(self, config: Optional[Dict] = None):
        super().__init__(config)
        
        # Agent-specific parameters
        self.algorithm = self.config.get('algorithm', 'PPO')
        self.policy = self.config.get('policy', 'MlpPolicy')
        self.verbose = self.config.get('verbose', 1)
        
        # Model parameters
        self.model_params = self.config.get('model_params', {})
        
        # Security parameters
        self.threat_detection_threshold = self.config.get('threat_detection_threshold', 0.7)
        self.false_alarm_penalty = self.config.get('false_alarm_penalty', 0.3)
        self.missed_threat_penalty = self.config.get('missed_threat_penalty', 2.0)
        
        logger.info(f"Initialized SecurityAgent with algorithm: {self.algorithm}")
    
    def build_model(self, observation_space, action_space) -> Any:
        """Build the RL model."""
        # Return None - will be created in train method with environment
        return None
    
    def train(self, env, total_timesteps: int = 10000) -> Dict[str, Any]:
        """Train the security monitoring agent."""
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
            best_model_save_path='./models/security/',
            log_path='./logs/security/',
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
        """Predict security actions for given observation."""
        if not self.is_trained:
            logger.warning("Model is not trained. Using random actions.")
            # Random actions within valid range
            action = np.random.uniform(
                low=self.model.action_space.low if self.model else np.array([0.0, 0.0, 0.0, 0.0]),
                high=self.model.action_space.high if self.model else np.array([3.0, 2.0, 1.0, 1.0])
            )
            return action, None
        
        # Use trained model for prediction
        action, _states = self.model.predict(observation, deterministic=True)
        
        # Add action interpretation
        info = {
            'alert_level': float(action[0]),
            'access_control': float(action[1]),
            'camera_activation': float(action[2]),
            'lockdown_status': float(action[3]),
            'threat_level': self._calculate_threat_level(action),
            'recommended_actions': self._get_recommended_actions(action)
        }
        
        return action, info
    
    def _calculate_threat_level(self, action: np.ndarray) -> str:
        """Calculate threat level based on actions."""
        alert_level = action[0]
        lockdown_status = action[3]
        
        if lockdown_status > 0.8:
            return "CRITICAL"
        elif alert_level > 2.5:
            return "HIGH"
        elif alert_level > 1.5:
            return "MEDIUM"
        elif alert_level > 0.5:
            return "LOW"
        else:
            return "NORMAL"
    
    def _get_recommended_actions(self, action: np.ndarray) -> List[str]:
        """Get recommended actions based on predicted actions."""
        recommendations = []
        
        alert_level = action[0]
        access_control = action[1]
        camera_activation = action[2]
        lockdown_status = action[3]
        
        if alert_level > 2.0:
            recommendations.append("Issue security alert")
        
        if access_control < 0.5:
            recommendations.append("Restrict access")
        elif access_control > 1.5:
            recommendations.append("Open access")
        
        if camera_activation > 0.7:
            recommendations.append("Activate cameras")
        
        if lockdown_status > 0.5:
            recommendations.append("Initiate lockdown")
        
        return recommendations
    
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
    
    def evaluate_security_performance(self, env, n_episodes: int = 10) -> Dict[str, float]:
        """Evaluate security monitoring performance."""
        if not self.is_trained:
            logger.warning("Model is not trained. Evaluation may not be meaningful.")
        
        threat_detections = []
        false_alarms = []
        missed_threats = []
        response_times = []
        
        for episode in range(n_episodes):
            obs, _ = env.reset()
            done = False
            
            episode_threats = 0
            episode_false_alarms = 0
            episode_missed = 0
            episode_response_time = 0
            
            while not done:
                action, _ = self.predict(obs)
                obs, reward, terminated, truncated, info = env.step(action)
                
                # Analyze security performance
                if 'threat_detected' in info:
                    if info['threat_detected']:
                        episode_threats += 1
                
                if 'false_alarm' in info:
                    if info['false_alarm']:
                        episode_false_alarms += 1
                
                if 'missed_threat' in info:
                    if info['missed_threat']:
                        episode_missed += 1
                
                # Calculate response time (simplified)
                if 'threat_detected' in info and info['threat_detected']:
                    episode_response_time += 1
                
                done = terminated or truncated
            
            threat_detections.append(episode_threats)
            false_alarms.append(episode_false_alarms)
            missed_threats.append(episode_missed)
            response_times.append(episode_response_time)
        
        # Calculate performance metrics
        total_threats = sum(threat_detections)
        total_false_alarms = sum(false_alarms)
        total_missed = sum(missed_threats)
        
        precision = total_threats / (total_threats + total_false_alarms) if (total_threats + total_false_alarms) > 0 else 0
        recall = total_threats / (total_threats + total_missed) if (total_threats + total_missed) > 0 else 0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        metrics = {
            'threats_detected': total_threats,
            'false_alarms': total_false_alarms,
            'missed_threats': total_missed,
            'precision': precision,
            'recall': recall,
            'f1_score': f1_score,
            'avg_response_time': np.mean(response_times),
            'detection_rate': total_threats / (total_threats + total_missed) if (total_threats + total_missed) > 0 else 0
        }
        
        logger.info(f"Security performance evaluation metrics: {metrics}")
        return metrics
    
    def analyze_security_patterns(self, env, n_episodes: int = 5) -> Dict[str, Any]:
        """Analyze security patterns and threat detection strategies."""
        if not self.is_trained:
            logger.warning("Model is not trained. Analysis may not be meaningful.")
        
        patterns = {
            'hourly_threat_detection': {},
            'threat_type_distribution': {},
            'action_patterns': {
                'alert_levels': [],
                'access_controls': [],
                'camera_activations': [],
                'lockdown_statuses': []
            },
            'false_alarm_patterns': {},
            'response_time_analysis': []
        }
        
        for episode in range(n_episodes):
            obs, _ = env.reset()
            done = False
            
            while not done:
                action, info = self.predict(obs)
                obs, reward, terminated, truncated, step_info = env.step(action)
                
                # Analyze threat detection patterns
                hour = step_info.get('hour', 12)
                if hour not in patterns['hourly_threat_detection']:
                    patterns['hourly_threat_detection'][hour] = {'threats': 0, 'total': 0}
                
                patterns['hourly_threat_detection'][hour]['total'] += 1
                
                if 'threat_detected' in step_info and step_info['threat_detected']:
                    patterns['hourly_threat_detection'][hour]['threats'] += 1
                
                # Analyze action patterns
                patterns['action_patterns']['alert_levels'].append(info['alert_level'])
                patterns['action_patterns']['access_controls'].append(info['access_control'])
                patterns['action_patterns']['camera_activations'].append(info['camera_activation'])
                patterns['action_patterns']['lockdown_statuses'].append(info['lockdown_status'])
                
                # Analyze false alarm patterns
                if 'false_alarm' in step_info and step_info['false_alarm']:
                    if hour not in patterns['false_alarm_patterns']:
                        patterns['false_alarm_patterns'][hour] = 0
                    patterns['false_alarm_patterns'][hour] += 1
                
                # Response time analysis
                if 'threat_detected' in step_info and step_info['threat_detected']:
                    patterns['response_time_analysis'].append(step_info.get('response_time', 0))
                
                done = terminated or truncated
        
        # Calculate summary statistics
        for hour in patterns['hourly_threat_detection']:
            data = patterns['hourly_threat_detection'][hour]
            data['detection_rate'] = data['threats'] / data['total'] if data['total'] > 0 else 0
        
        # Calculate action statistics
        for key in patterns['action_patterns']:
            data = patterns['action_patterns'][key]
            patterns['action_patterns'][key] = {
                'mean': np.mean(data),
                'std': np.std(data),
                'min': np.min(data),
                'max': np.max(data)
            }
        
        # Calculate response time statistics
        if patterns['response_time_analysis']:
            patterns['response_time_analysis'] = {
                'mean': np.mean(patterns['response_time_analysis']),
                'std': np.std(patterns['response_time_analysis']),
                'min': np.min(patterns['response_time_analysis']),
                'max': np.max(patterns['response_time_analysis'])
            }
        
        logger.info(f"Security pattern analysis completed")
        return patterns
    
    def get_security_recommendations(self, current_conditions: Dict) -> Dict[str, Any]:
        """Get security recommendations based on current conditions."""
        if not self.is_trained:
            return {
                'recommendation': 'Model not trained. Please train the agent first.',
                'confidence': 0.0
            }
        
        # Convert current conditions to observation format
        obs = np.array([
            current_conditions.get('access_events', 0),
            current_conditions.get('anomalies', 0),
            current_conditions.get('motion_detected', 0),
            current_conditions.get('door_open', 0),
            current_conditions.get('window_open', 0),
            current_conditions.get('hour', 12),
            current_conditions.get('day_of_week', 0)
        ])
        
        # Get prediction
        action, info = self.predict(obs)
        
        # Generate recommendations
        recommendations = {
            'threat_level': info['threat_level'],
            'alert_level': info['alert_level'],
            'access_control': ['restricted', 'normal', 'open'][int(info['access_control'])],
            'camera_activation': 'active' if info['camera_activation'] > 0.5 else 'inactive',
            'lockdown_status': 'active' if info['lockdown_status'] > 0.5 else 'inactive',
            'recommended_actions': info['recommended_actions'],
            'confidence': 0.8  # Placeholder
        }
        
        return recommendations
    
    def detect_anomalies(self, observations: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """Detect security anomalies in a sequence of observations."""
        if not self.is_trained:
            logger.warning("Model is not trained. Using random anomaly detection.")
            anomalies = np.random.random(len(observations)) > 0.8
            return anomalies, {}
        
        anomaly_scores = []
        threat_levels = []
        
        for obs in observations:
            action, info = self.predict(obs)
            
            # Calculate anomaly score based on alert level and threat indicators
            anomaly_score = action[0] / 3.0  # Normalize alert level
            anomaly_scores.append(anomaly_score)
            threat_levels.append(info['threat_level'])
        
        # Convert to binary anomaly detection
        anomalies = np.array(anomaly_scores) > self.threat_detection_threshold
        
        # Generate summary
        summary = {
            'total_anomalies': int(np.sum(anomalies)),
            'anomaly_rate': float(np.mean(anomalies)),
            'avg_threat_level': np.mean(anomaly_scores),
            'threat_level_distribution': {
                level: int(np.sum(np.array(threat_levels) == level))
                for level in ['NORMAL', 'LOW', 'MEDIUM', 'HIGH', 'CRITICAL']
            }
        }
        
        return anomalies, summary

