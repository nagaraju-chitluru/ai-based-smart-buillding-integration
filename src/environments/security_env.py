"""
Security monitoring environment for reinforcement learning.
"""

import gymnasium as gym
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from gymnasium import spaces
import logging

logger = logging.getLogger(__name__)


class SecurityMonitoringEnv(gym.Env):
    """
    Environment for security monitoring using reinforcement learning.
    
    The agent learns to detect security anomalies and manage access control
    based on sensor data and behavioral patterns.
    """
    
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}
    
    def __init__(self, data: pd.DataFrame, config: Optional[Dict] = None):
        super().__init__()
        
        self.config = config or {}
        self.data = data.copy()
        self.current_step = 0
        self.max_steps = len(data) - 1
        
        # Environment parameters
        self.security_threshold = self.config.get('security_threshold', 70.0)
        self.alert_threshold = self.config.get('alert_threshold', 50.0)
        self.lockdown_threshold = self.config.get('lockdown_threshold', 30.0)
        
        # Reward weights
        self.reward_weights = self.config.get('reward_weights', {
            'threat_detection': 1.0,
            'false_alarm_penalty': -0.3,
            'missed_threat_penalty': -2.0,
            'system_stability': 0.2,
            'access_efficiency': 0.1
        })
        
        # Define observation space
        self.observation_space = self._define_observation_space()
        
        # Define action space (security actions)
        # Actions: [alert_level, access_control, camera_activation, lockdown_status]
        self.action_space = spaces.Box(
            low=np.array([0.0, 0.0, 0.0, 0.0]),  # min values
            high=np.array([3.0, 2.0, 1.0, 1.0]),  # max values
            dtype=np.float32
        )
        
        # Initialize state
        self.reset()
    
    def _define_observation_space(self) -> spaces.Space:
        """Define the observation space based on available features."""
        # Get feature columns from data
        feature_cols = [col for col in self.data.columns if col != 'security_score']
        
        # Add current security state
        obs_shape = (len(feature_cols) + 4,)  # +4 for current security state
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
        self.security_events = []
        self.threats_detected = []
        self.false_alarms = []
        self.system_state = {
            'alert_level': 0.0,  # 0: normal, 1: low, 2: medium, 3: high
            'access_control': 1.0,  # 0: restricted, 1: normal, 2: open
            'camera_activation': 0.5,  # 0: off, 1: on
            'lockdown_status': 0.0  # 0: normal, 1: lockdown
        }
        
        # Get initial observation
        observation = self._get_observation()
        info = self._get_info()
        
        return observation, info
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """Execute one step in the environment."""
        # Parse action
        alert_level, access_control, camera_activation, lockdown_status = action
        
        # Update system state
        self.system_state['alert_level'] = np.clip(alert_level, 0.0, 3.0)
        self.system_state['access_control'] = np.clip(access_control, 0.0, 2.0)
        self.system_state['camera_activation'] = np.clip(camera_activation, 0.0, 1.0)
        self.system_state['lockdown_status'] = np.clip(lockdown_status, 0.0, 1.0)
        
        # Get current state
        current_obs = self._get_observation()
        current_data = self.data.iloc[self.current_step]
        
        # Analyze security events
        security_analysis = self._analyze_security_events(current_data)
        self.security_events.append(security_analysis)
        
        # Detect threats
        threat_detected = self._detect_threats(current_data, security_analysis)
        self.threats_detected.append(threat_detected)
        
        # Check for false alarms
        false_alarm = self._check_false_alarm(current_data, threat_detected)
        self.false_alarms.append(false_alarm)
        
        # Calculate reward
        reward = self._calculate_reward(current_data, threat_detected, false_alarm, security_analysis)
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
        feature_cols = [col for col in self.data.columns if col != 'security_score']
        observation = current_row[feature_cols].values.astype(np.float32)
        
        # Add current security state
        security_state = np.array([
            self.system_state['alert_level'],
            self.system_state['access_control'],
            self.system_state['camera_activation'],
            self.system_state['lockdown_status']
        ], dtype=np.float32)
        
        # Combine features and security state
        full_observation = np.concatenate([observation, security_state])
        
        return full_observation
    
    def _analyze_security_events(self, current_data: pd.Series) -> Dict[str, float]:
        """Analyze current security events and calculate risk scores."""
        analysis = {
            'access_risk': 0.0,
            'motion_risk': 0.0,
            'breach_risk': 0.0,
            'anomaly_risk': 0.0,
            'overall_risk': 0.0
        }
        
        # Access risk
        if 'access_events' in current_data:
            access_events = current_data['access_events']
            analysis['access_risk'] = min(access_events * 10, 100)  # Scale to 0-100
        
        # Motion risk
        if 'motion_detected' in current_data:
            motion_detected = current_data['motion_detected']
            analysis['motion_risk'] = motion_detected * 50  # Scale to 0-50
        
        # Breach risk
        if 'door_open' in current_data and 'window_open' in current_data:
            breach_events = current_data['door_open'] + current_data['window_open']
            analysis['breach_risk'] = min(breach_events * 25, 100)  # Scale to 0-100
        
        # Anomaly risk
        if 'anomalies' in current_data:
            anomalies = current_data['anomalies']
            analysis['anomaly_risk'] = anomalies * 100  # Scale to 0-100
        
        # Overall risk (weighted combination)
        analysis['overall_risk'] = (
            analysis['access_risk'] * 0.2 +
            analysis['motion_risk'] * 0.3 +
            analysis['breach_risk'] * 0.3 +
            analysis['anomaly_risk'] * 0.2
        )
        
        return analysis
    
    def _detect_threats(self, current_data: pd.Series, security_analysis: Dict[str, float]) -> bool:
        """Detect if there's a security threat based on current data and analysis."""
        # Check for high-risk events
        if security_analysis['overall_risk'] > self.security_threshold:
            return True
        
        # Check for specific threat indicators
        if current_data.get('anomalies', 0) > 0:
            return True
        
        if current_data.get('door_open', 0) > 0 and current_data.get('motion_detected', 0) > 0:
            return True
        
        # Check for unusual access patterns
        if current_data.get('access_events', 0) > 2:  # More than 2 access events
            return True
        
        return False
    
    def _check_false_alarm(self, current_data: pd.Series, threat_detected: bool) -> bool:
        """Check if the threat detection is a false alarm."""
        if not threat_detected:
            return False
        
        # Check if security score is actually high (indicating no real threat)
        security_score = current_data.get('security_score', 100)
        if security_score > 80:  # High security score means no threat
            return True
        
        # Check for normal business hours (less likely to be real threats)
        hour = current_data.index.hour if hasattr(current_data.index, 'hour') else 12
        if 9 <= hour <= 17:  # Business hours
            return True
        
        return False
    
    def _calculate_reward(self, current_data: pd.Series, threat_detected: bool, 
                         false_alarm: bool, security_analysis: Dict[str, float]) -> float:
        """Calculate reward based on threat detection and system performance."""
        reward = 0.0
        
        # Threat detection reward
        if threat_detected and not false_alarm:
            reward += self.reward_weights['threat_detection']
        elif threat_detected and false_alarm:
            reward += self.reward_weights['false_alarm_penalty']
        elif not threat_detected and security_analysis['overall_risk'] > self.security_threshold:
            reward += self.reward_weights['missed_threat_penalty']
        
        # System stability reward
        if len(self.security_events) > 1:
            risk_std = np.std([event['overall_risk'] for event in self.security_events[-10:]])
            stability_bonus = max(0, 1.0 - risk_std / 50.0)
            reward += stability_bonus * self.reward_weights['system_stability']
        
        # Access efficiency reward
        if self.system_state['access_control'] == 1.0:  # Normal access
            reward += self.reward_weights['access_efficiency']
        
        # Camera activation efficiency
        if self.system_state['camera_activation'] > 0.5 and security_analysis['motion_risk'] > 0:
            reward += 0.1  # Bonus for using cameras when motion detected
        
        return reward
    
    def _get_info(self) -> Dict:
        """Get additional information about the current state."""
        info = {
            'step': self.current_step,
            'total_steps': self.max_steps,
            'episode_reward': sum(self.episode_rewards) if self.episode_rewards else 0.0,
            'threats_detected': sum(self.threats_detected),
            'false_alarms': sum(self.false_alarms),
            'system_state': self.system_state.copy(),
            'security_events': self.security_events.copy(),
            'threats_detected': self.threats_detected.copy(),
            'false_alarms': self.false_alarms.copy()
        }
        
        return info
    
    def render(self, mode: str = "human") -> Optional[np.ndarray]:
        """Render the environment."""
        if mode == "human":
            print(f"Step: {self.current_step}/{self.max_steps}")
            print(f"Episode Reward: {sum(self.episode_rewards):.2f}")
            print(f"Threats Detected: {sum(self.threats_detected)}")
            print(f"False Alarms: {sum(self.false_alarms)}")
            print(f"System State: {self.system_state}")
            
            if len(self.security_events) > 0:
                current_risk = self.security_events[-1]['overall_risk']
                print(f"Current Risk Level: {current_risk:.2f}")
        
        elif mode == "rgb_array":
            # Return a simple visualization as numpy array
            return np.zeros((100, 100, 3), dtype=np.uint8)
    
    def close(self):
        """Clean up resources."""
        pass
    
    def get_metrics(self) -> Dict[str, float]:
        """Get performance metrics for the episode."""
        if len(self.threats_detected) == 0:
            return {}
        
        # Calculate detection metrics
        total_threats = sum(self.threats_detected)
        total_false_alarms = sum(self.false_alarms)
        true_positives = total_threats - total_false_alarms
        false_positives = total_false_alarms
        
        # Calculate precision and recall
        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
        recall = true_positives / total_threats if total_threats > 0 else 0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        # Calculate average risk level
        avg_risk = np.mean([event['overall_risk'] for event in self.security_events]) if self.security_events else 0
        
        # Calculate system efficiency
        system_efficiency = 100 - (total_false_alarms / len(self.threats_detected) * 100) if len(self.threats_detected) > 0 else 100
        
        return {
            'threats_detected': total_threats,
            'false_alarms': total_false_alarms,
            'true_positives': true_positives,
            'false_positives': false_positives,
            'precision': precision,
            'recall': recall,
            'f1_score': f1_score,
            'avg_risk_level': avg_risk,
            'system_efficiency': system_efficiency,
            'episode_reward': sum(self.episode_rewards)
        }

