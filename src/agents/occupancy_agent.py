"""
Occupancy monitoring agent using reinforcement learning.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
import logging
from stable_baselines3 import PPO, DQN, A2C
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnRewardThreshold
from stable_baselines3.common.monitor import Monitor
import torch

from .base_agent import BaseAgent

logger = logging.getLogger(__name__)


class OccupancyAgent(BaseAgent):
    """RL agent for occupancy monitoring and prediction."""
    
    def __init__(self, config: Optional[Dict] = None):
        super().__init__(config)
        
        # Agent-specific parameters
        self.algorithm = self.config.get('algorithm', 'PPO')
        self.policy = self.config.get('policy', 'MlpPolicy')
        self.verbose = self.config.get('verbose', 1)
        
        # Model parameters
        self.model_params = self.config.get('model_params', {})
        
        logger.info(f"Initialized OccupancyAgent with algorithm: {self.algorithm}")
    
    def build_model(self, observation_space, action_space) -> Any:
        """Build the RL model."""
        # Return None - will be created in train method with environment
        return None
    
    def train(self, env, total_timesteps: int = 10000) -> Dict[str, Any]:
        """Train the occupancy monitoring agent."""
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
            elif self.algorithm == 'DQN':
                self.model = DQN(
                    self.policy,
                    env=env,
                    learning_rate=self.learning_rate,
                    verbose=self.verbose,
                    **self.model_params
                )
            elif self.algorithm == 'A2C':
                self.model = A2C(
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
            best_model_save_path='./models/occupancy/',
            log_path='./logs/occupancy/',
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
        """Predict occupancy for given observation."""
        if not self.is_trained:
            logger.warning("Model is not trained. Using random prediction.")
            # Random prediction
            action = np.random.randint(0, 2)
            return np.array([action]), None
        
        # Use trained model for prediction
        action, _states = self.model.predict(observation, deterministic=True)
        
        # Add confidence score if available
        info = {}
        if hasattr(self.model, 'predict_proba'):
            try:
                proba = self.model.predict_proba(observation)
                info['confidence'] = float(np.max(proba))
            except:
                pass
        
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
        elif self.algorithm == 'DQN':
            self.model = DQN.load(filepath)
        elif self.algorithm == 'A2C':
            self.model = A2C.load(filepath)
        else:
            raise ValueError(f"Unsupported algorithm: {self.algorithm}")
        
        self.is_trained = True
        logger.info(f"Model loaded from {filepath}")
    
    def evaluate_occupancy_accuracy(self, env, n_episodes: int = 10) -> Dict[str, float]:
        """Evaluate occupancy prediction accuracy."""
        if not self.is_trained:
            logger.warning("Model is not trained. Evaluation may not be meaningful.")
        
        accuracies = []
        precisions = []
        recalls = []
        f1_scores = []
        
        for episode in range(n_episodes):
            obs, _ = env.reset()
            done = False
            
            predictions = []
            actual_occupancy = []
            
            while not done:
                action, _ = self.predict(obs)
                obs, reward, terminated, truncated, info = env.step(action)
                
                # Store prediction and actual value
                predictions.append(action[0])
                actual_occupancy.append(info.get('actual_occupancy', 0))
                
                done = terminated or truncated
            
            # Calculate metrics for this episode
            if len(predictions) > 0:
                accuracy = sum(1 for p, a in zip(predictions, actual_occupancy) if p == a) / len(predictions)
                accuracies.append(accuracy)
                
                # Calculate precision, recall, F1
                tp = sum(1 for p, a in zip(predictions, actual_occupancy) if p == 1 and a == 1)
                fp = sum(1 for p, a in zip(predictions, actual_occupancy) if p == 1 and a == 0)
                fn = sum(1 for p, a in zip(predictions, actual_occupancy) if p == 0 and a == 1)
                
                precision = tp / (tp + fp) if (tp + fp) > 0 else 0
                recall = tp / (tp + fn) if (tp + fn) > 0 else 0
                f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
                
                precisions.append(precision)
                recalls.append(recall)
                f1_scores.append(f1)
        
        # Calculate average metrics
        metrics = {
            'accuracy': np.mean(accuracies),
            'precision': np.mean(precisions),
            'recall': np.mean(recalls),
            'f1_score': np.mean(f1_scores),
            'std_accuracy': np.std(accuracies),
            'std_precision': np.std(precisions),
            'std_recall': np.std(recalls),
            'std_f1_score': np.std(f1_scores)
        }
        
        logger.info(f"Occupancy evaluation metrics: {metrics}")
        return metrics
    
    def predict_occupancy_sequence(self, observations: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Predict occupancy for a sequence of observations."""
        if not self.is_trained:
            logger.warning("Model is not trained. Using random predictions.")
            predictions = np.random.randint(0, 2, size=len(observations))
            confidences = np.random.random(size=len(observations))
            return predictions, confidences
        
        predictions = []
        confidences = []
        
        for obs in observations:
            action, info = self.predict(obs)
            predictions.append(action[0])
            confidences.append(info.get('confidence', 0.5) if info else 0.5)
        
        return np.array(predictions), np.array(confidences)
    
    def get_feature_importance(self) -> Optional[Dict[str, float]]:
        """Get feature importance if available."""
        if not self.is_trained or self.model is None:
            return None
        
        # This is a placeholder - actual implementation depends on the model type
        # For tree-based models, we could extract feature importance
        # For neural networks, we could use gradient-based methods
        
        logger.info("Feature importance not implemented for this model type")
        return None
    
    def analyze_prediction_patterns(self, env, n_episodes: int = 5) -> Dict[str, Any]:
        """Analyze prediction patterns and behaviors."""
        if not self.is_trained:
            logger.warning("Model is not trained. Analysis may not be meaningful.")
        
        prediction_patterns = {
            'hourly_accuracy': {},
            'occupancy_rate': 0,
            'false_positive_rate': 0,
            'false_negative_rate': 0,
            'prediction_confidence': []
        }
        
        total_predictions = 0
        total_actual_occupied = 0
        false_positives = 0
        false_negatives = 0
        
        for episode in range(n_episodes):
            obs, _ = env.reset()
            done = False
            
            while not done:
                action, info = self.predict(obs)
                obs, reward, terminated, truncated, info = env.step(action)
                
                # Analyze prediction
                predicted = action[0]
                actual = info.get('actual_occupancy', 0)
                confidence = info.get('confidence', 0.5) if info else 0.5
                
                total_predictions += 1
                total_actual_occupied += actual
                
                if predicted == 1 and actual == 0:
                    false_positives += 1
                elif predicted == 0 and actual == 1:
                    false_negatives += 1
                
                prediction_patterns['prediction_confidence'].append(confidence)
                
                # Track hourly accuracy
                hour = info.get('hour', 12)
                if hour not in prediction_patterns['hourly_accuracy']:
                    prediction_patterns['hourly_accuracy'][hour] = {'correct': 0, 'total': 0}
                
                prediction_patterns['hourly_accuracy'][hour]['total'] += 1
                if predicted == actual:
                    prediction_patterns['hourly_accuracy'][hour]['correct'] += 1
                
                done = terminated or truncated
        
        # Calculate final metrics
        prediction_patterns['occupancy_rate'] = total_actual_occupied / total_predictions
        prediction_patterns['false_positive_rate'] = false_positives / total_predictions
        prediction_patterns['false_negative_rate'] = false_negatives / total_predictions
        prediction_patterns['avg_confidence'] = np.mean(prediction_patterns['prediction_confidence'])
        
        # Calculate hourly accuracy
        for hour in prediction_patterns['hourly_accuracy']:
            data = prediction_patterns['hourly_accuracy'][hour]
            data['accuracy'] = data['correct'] / data['total'] if data['total'] > 0 else 0
        
        logger.info(f"Prediction pattern analysis completed")
        return prediction_patterns

