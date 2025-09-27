"""
Base agent class for smart building RL agents.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
import logging
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


class BaseAgent(ABC):
    """Base class for all smart building RL agents."""
    
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        self.training_history = []
        self.evaluation_history = []
        self.model = None
        self.is_trained = False
        
        # Training parameters
        self.learning_rate = self.config.get('learning_rate', 0.001)
        self.batch_size = self.config.get('batch_size', 32)
        self.epochs = self.config.get('epochs', 100)
        self.epsilon = self.config.get('epsilon', 0.1)
        self.epsilon_decay = self.config.get('epsilon_decay', 0.995)
        self.epsilon_min = self.config.get('epsilon_min', 0.01)
        
        # Evaluation parameters
        self.evaluation_episodes = self.config.get('evaluation_episodes', 10)
        
        logger.info(f"Initialized {self.__class__.__name__} with config: {self.config}")
    
    @abstractmethod
    def build_model(self, observation_space, action_space) -> Any:
        """Build the RL model."""
        pass
    
    @abstractmethod
    def train(self, env, total_timesteps: int = 10000) -> Dict[str, Any]:
        """Train the agent."""
        pass
    
    @abstractmethod
    def predict(self, observation: np.ndarray) -> Tuple[np.ndarray, Optional[Dict]]:
        """Predict action for given observation."""
        pass
    
    @abstractmethod
    def save_model(self, filepath: str) -> None:
        """Save the trained model."""
        pass
    
    @abstractmethod
    def load_model(self, filepath: str) -> None:
        """Load a trained model."""
        pass
    
    def evaluate(self, env, n_episodes: int = None) -> Dict[str, float]:
        """Evaluate the agent's performance."""
        if n_episodes is None:
            n_episodes = self.evaluation_episodes
        
        if not self.is_trained:
            logger.warning("Agent is not trained. Evaluation may not be meaningful.")
        
        episode_rewards = []
        episode_lengths = []
        metrics_history = []
        
        for episode in range(n_episodes):
            obs, _ = env.reset()
            episode_reward = 0
            episode_length = 0
            done = False
            
            while not done:
                action, _ = self.predict(obs)
                obs, reward, terminated, truncated, info = env.step(action)
                episode_reward += reward
                episode_length += 1
                done = terminated or truncated
            
            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_length)
            
            # Collect metrics if available
            if hasattr(env, 'get_metrics'):
                metrics = env.get_metrics()
                metrics_history.append(metrics)
        
        # Calculate evaluation metrics
        eval_metrics = {
            'mean_reward': np.mean(episode_rewards),
            'std_reward': np.std(episode_rewards),
            'mean_length': np.mean(episode_lengths),
            'std_length': np.std(episode_lengths),
            'min_reward': np.min(episode_rewards),
            'max_reward': np.max(episode_rewards)
        }
        
        # Add task-specific metrics if available
        if metrics_history:
            task_metrics = self._aggregate_task_metrics(metrics_history)
            eval_metrics.update(task_metrics)
        
        self.evaluation_history.append(eval_metrics)
        logger.info(f"Evaluation completed. Mean reward: {eval_metrics['mean_reward']:.2f}")
        
        return eval_metrics
    
    def _aggregate_task_metrics(self, metrics_history: List[Dict]) -> Dict[str, float]:
        """Aggregate task-specific metrics across episodes."""
        aggregated = {}
        
        # Get all metric keys
        all_keys = set()
        for metrics in metrics_history:
            all_keys.update(metrics.keys())
        
        # Calculate mean for each metric
        for key in all_keys:
            values = [metrics.get(key, 0) for metrics in metrics_history if key in metrics]
            if values and all(isinstance(v, (int, float)) for v in values):
                aggregated[f'mean_{key}'] = np.mean(values)
                aggregated[f'std_{key}'] = np.std(values)
        
        return aggregated
    
    def get_training_history(self) -> List[Dict]:
        """Get training history."""
        return self.training_history
    
    def get_evaluation_history(self) -> List[Dict]:
        """Get evaluation history."""
        return self.evaluation_history
    
    def update_epsilon(self) -> None:
        """Update epsilon for epsilon-greedy exploration."""
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
    
    def get_epsilon(self) -> float:
        """Get current epsilon value."""
        return self.epsilon
    
    def set_epsilon(self, epsilon: float) -> None:
        """Set epsilon value."""
        self.epsilon = max(self.epsilon_min, min(1.0, epsilon))
    
    def reset_training_history(self) -> None:
        """Reset training history."""
        self.training_history = []
    
    def reset_evaluation_history(self) -> None:
        """Reset evaluation history."""
        self.evaluation_history = []
    
    def get_config(self) -> Dict:
        """Get agent configuration."""
        return self.config.copy()
    
    def update_config(self, new_config: Dict) -> None:
        """Update agent configuration."""
        self.config.update(new_config)
        logger.info(f"Updated config for {self.__class__.__name__}: {new_config}")
    
    def __str__(self) -> str:
        return f"{self.__class__.__name__}(trained={self.is_trained}, epsilon={self.epsilon:.3f})"
    
    def __repr__(self) -> str:
        return self.__str__()
