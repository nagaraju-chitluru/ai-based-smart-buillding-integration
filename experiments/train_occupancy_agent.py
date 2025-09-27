#!/usr/bin/env python3
"""
Training script for occupancy monitoring agent.
"""

import sys
import os
import logging
import argparse
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from data import DataLoader, DataPreprocessor, FeatureExtractor
from environments import OccupancyMonitoringEnv
from agents import OccupancyAgent

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description='Train occupancy monitoring agent')
    parser.add_argument('--timesteps', type=int, default=10000, help='Training timesteps')
    parser.add_argument('--algorithm', type=str, default='PPO', choices=['PPO', 'DQN', 'A2C'], help='RL algorithm')
    parser.add_argument('--learning-rate', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    parser.add_argument('--epochs', type=int, default=100, help='Training epochs')
    parser.add_argument('--save-model', type=str, default='models/occupancy_agent', help='Model save path')
    parser.add_argument('--config', type=str, help='Configuration file path')
    
    args = parser.parse_args()
    
    # Load configuration
    config = {
        'algorithm': args.algorithm,
        'learning_rate': args.learning_rate,
        'batch_size': args.batch_size,
        'epochs': args.epochs,
        'verbose': 1
    }
    
    logger.info(f"Starting occupancy agent training with config: {config}")
    
    try:
        # Load and preprocess data
        logger.info("Loading and preprocessing data...")
        data_loader = DataLoader()
        abode_data = data_loader.load_abode_data()
        
        preprocessor = DataPreprocessor()
        processed_data = preprocessor.preprocess_abode_data(abode_data)
        
        feature_extractor = FeatureExtractor()
        features = feature_extractor.extract_occupancy_features(processed_data)
        
        # Scale features
        scaled_data = preprocessor.scale_features(features, 'abode', method='standard')
        
        logger.info(f"Data loaded: {len(scaled_data)} samples, {len(scaled_data.columns)} features")
        
        # Create environment
        logger.info("Creating occupancy monitoring environment...")
        env = OccupancyMonitoringEnv(scaled_data, config)
        
        # Create agent
        logger.info("Creating occupancy agent...")
        agent = OccupancyAgent(config)
        
        # Train agent
        logger.info(f"Training agent for {args.timesteps} timesteps...")
        training_info = agent.train(env, total_timesteps=args.timesteps)
        
        # Save model
        os.makedirs(os.path.dirname(args.save_model), exist_ok=True)
        agent.save_model(args.save_model)
        logger.info(f"Model saved to {args.save_model}")
        
        # Evaluate agent
        logger.info("Evaluating agent...")
        eval_metrics = agent.evaluate(env, n_episodes=5)
        logger.info(f"Evaluation metrics: {eval_metrics}")
        
        # Evaluate occupancy accuracy
        occupancy_metrics = agent.evaluate_occupancy_accuracy(env, n_episodes=5)
        logger.info(f"Occupancy accuracy metrics: {occupancy_metrics}")
        
        # Analyze prediction patterns
        patterns = agent.analyze_prediction_patterns(env, n_episodes=3)
        logger.info(f"Prediction patterns analyzed")
        
        logger.info("Training completed successfully!")
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise


if __name__ == "__main__":
    main()

