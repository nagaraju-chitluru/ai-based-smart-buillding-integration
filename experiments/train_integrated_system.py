#!/usr/bin/env python3
"""
Training script for integrated smart building system.
"""

import sys
import os
import logging
import argparse
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from data import DataLoader, DataPreprocessor, FeatureExtractor
from environments import IntegratedBuildingEnv
from agents import IntegratedAgent

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description='Train integrated smart building system')
    parser.add_argument('--timesteps', type=int, default=20000, help='Training timesteps')
    parser.add_argument('--algorithm', type=str, default='PPO', choices=['PPO', 'SAC', 'TD3'], help='RL algorithm')
    parser.add_argument('--learning-rate', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    parser.add_argument('--epochs', type=int, default=100, help='Training epochs')
    parser.add_argument('--save-model', type=str, default='models/integrated_agent', help='Model save path')
    parser.add_argument('--train-sub-agents', action='store_true', help='Train sub-agents first')
    parser.add_argument('--config', type=str, help='Configuration file path')
    
    args = parser.parse_args()
    
    # Load configuration
    config = {
        'algorithm': args.algorithm,
        'learning_rate': args.learning_rate,
        'batch_size': args.batch_size,
        'epochs': args.epochs,
        'verbose': 1,
        'integration_weights': {
            'occupancy': 0.3,
            'energy': 0.4,
            'security': 0.3
        },
        'occupancy': {
            'algorithm': 'PPO',
            'learning_rate': 0.001
        },
        'energy': {
            'algorithm': 'SAC',
            'learning_rate': 0.001
        },
        'security': {
            'algorithm': 'PPO',
            'learning_rate': 0.001
        }
    }
    
    logger.info(f"Starting integrated system training with config: {config}")
    
    try:
        # Load and preprocess data
        logger.info("Loading and preprocessing data...")
        data_loader = DataLoader()
        
        # Load all datasets
        abode_data = data_loader.load_abode_data()
        energy_data = data_loader.load_energy_data()
        security_data = data_loader.load_security_data()
        
        # Preprocess data
        preprocessor = DataPreprocessor()
        feature_extractor = FeatureExtractor()
        
        # Process occupancy data
        processed_abode = preprocessor.preprocess_abode_data(abode_data)
        occupancy_features = feature_extractor.extract_occupancy_features(processed_abode)
        scaled_occupancy = preprocessor.scale_features(occupancy_features, 'abode', method='standard')
        
        # Process energy data
        processed_energy = preprocessor.preprocess_energy_data(energy_data)
        energy_features = feature_extractor.extract_energy_features(processed_energy)
        scaled_energy = preprocessor.scale_features(energy_features, 'energy', method='standard')
        
        # Process security data
        processed_security = preprocessor.preprocess_security_data(security_data)
        security_features = feature_extractor.extract_security_features(processed_security)
        scaled_security = preprocessor.scale_features(security_features, 'security', method='standard')
        
        # Combine data for integrated environment
        # For simplicity, we'll use the energy data as the base and add other features
        integrated_data = scaled_energy.copy()
        
        # Add occupancy features
        for col in scaled_occupancy.columns:
            if col not in integrated_data.columns:
                integrated_data[col] = 0.0  # Default value
        
        # Add security features
        for col in scaled_security.columns:
            if col not in integrated_data.columns:
                integrated_data[col] = 0.0  # Default value
        
        logger.info(f"Integrated data loaded: {len(integrated_data)} samples, {len(integrated_data.columns)} features")
        
        # Create integrated environment
        logger.info("Creating integrated building environment...")
        env = IntegratedBuildingEnv(integrated_data, config)
        
        # Create integrated agent
        logger.info("Creating integrated agent...")
        agent = IntegratedAgent(config)
        
        # Train sub-agents first if requested
        if args.train_sub_agents:
            logger.info("Training sub-agents first...")
            sub_agent_results = agent.train_sub_agents(env, total_timesteps=args.timesteps // 2)
            logger.info(f"Sub-agent training results: {sub_agent_results}")
        
        # Train integrated agent
        logger.info(f"Training integrated agent for {args.timesteps} timesteps...")
        training_info = agent.train(env, total_timesteps=args.timesteps)
        
        # Save model
        os.makedirs(os.path.dirname(args.save_model), exist_ok=True)
        agent.save_model(args.save_model)
        logger.info(f"Model saved to {args.save_model}")
        
        # Evaluate agent
        logger.info("Evaluating integrated agent...")
        eval_metrics = agent.evaluate(env, n_episodes=5)
        logger.info(f"Evaluation metrics: {eval_metrics}")
        
        # Evaluate integrated performance
        integrated_metrics = agent.evaluate_integrated_performance(env, n_episodes=5)
        logger.info(f"Integrated performance metrics: {integrated_metrics}")
        
        # Get system recommendations
        current_conditions = {
            'power_consumption': 50.0,
            'temperature': 22.0,
            'humidity': 50.0,
            'occupancy': 0,
            'outdoor_temp': 20.0,
            'access_events': 0,
            'anomalies': 0,
            'motion_detected': 0,
            'hour': 12,
            'day_of_week': 0
        }
        
        recommendations = agent.get_system_recommendations(current_conditions)
        logger.info(f"System recommendations: {recommendations}")
        
        # Get sub-agent status
        sub_agent_status = agent.get_sub_agent_status()
        logger.info(f"Sub-agent status: {sub_agent_status}")
        
        logger.info("Integrated system training completed successfully!")
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise


if __name__ == "__main__":
    main()
