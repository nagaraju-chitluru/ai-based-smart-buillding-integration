#!/usr/bin/env python3
"""
Demo script for Smart Building AI System.
This script demonstrates the complete pipeline from data loading to model training and evaluation.
"""

import sys
import os
import logging
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from data import DataLoader, DataPreprocessor, FeatureExtractor
from environments import OccupancyMonitoringEnv, EnergyOptimizationEnv, SecurityMonitoringEnv, IntegratedBuildingEnv
from agents import OccupancyAgent, EnergyAgent, SecurityAgent, IntegratedAgent

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def demo_data_processing():
    """Demonstrate data loading and preprocessing."""
    logger.info("=== Data Processing Demo ===")
    
    # Initialize data loader
    data_loader = DataLoader()
    
    # Load datasets
    logger.info("Loading datasets...")
    abode_data = data_loader.load_abode_data()
    energy_data = data_loader.load_energy_data()
    security_data = data_loader.load_security_data()
    
    logger.info(f"ABODE data shape: {abode_data.shape}")
    logger.info(f"Energy data shape: {energy_data.shape}")
    logger.info(f"Security data shape: {security_data.shape}")
    
    # Preprocess data
    preprocessor = DataPreprocessor()
    feature_extractor = FeatureExtractor()
    
    # Process ABODE data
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
    
    logger.info(f"Processed occupancy data shape: {scaled_occupancy.shape}")
    logger.info(f"Processed energy data shape: {scaled_energy.shape}")
    logger.info(f"Processed security data shape: {scaled_security.shape}")
    
    return scaled_occupancy, scaled_energy, scaled_security


def demo_occupancy_agent(occupancy_data):
    """Demonstrate occupancy monitoring agent."""
    logger.info("=== Occupancy Agent Demo ===")
    
    # Create environment
    env = OccupancyMonitoringEnv(occupancy_data)
    
    # Create agent
    agent = OccupancyAgent({
        'algorithm': 'PPO',
        'learning_rate': 0.001,
        'verbose': 0
    })
    
    # Train agent (short training for demo)
    logger.info("Training occupancy agent...")
    training_info = agent.train(env, total_timesteps=1000)
    logger.info(f"Training completed: {training_info}")
    
    # Evaluate agent
    logger.info("Evaluating occupancy agent...")
    eval_metrics = agent.evaluate(env, n_episodes=3)
    logger.info(f"Evaluation metrics: {eval_metrics}")
    
    # Test prediction
    obs, _ = env.reset()
    action, info = agent.predict(obs)
    try:
        if hasattr(action, '__len__') and len(action) > 0:
            logger.info(f"Sample prediction: {action[0]}, info: {info}")
        else:
            logger.info(f"Sample prediction: {action}, info: {info}")
    except (TypeError, IndexError):
        logger.info(f"Sample prediction: {action}, info: {info}")
    
    return agent


def demo_energy_agent(energy_data):
    """Demonstrate energy optimization agent."""
    logger.info("=== Energy Agent Demo ===")
    
    # Create environment
    env = EnergyOptimizationEnv(energy_data)
    
    # Create agent
    agent = EnergyAgent({
        'algorithm': 'SAC',
        'learning_rate': 0.001,
        'verbose': 0
    })
    
    # Train agent (short training for demo)
    logger.info("Training energy agent...")
    training_info = agent.train(env, total_timesteps=1000)
    logger.info(f"Training completed: {training_info}")
    
    # Evaluate agent
    logger.info("Evaluating energy agent...")
    eval_metrics = agent.evaluate(env, n_episodes=3)
    logger.info(f"Evaluation metrics: {eval_metrics}")
    
    # Test prediction
    obs, _ = env.reset()
    action, info = agent.predict(obs)
    try:
        if hasattr(action, '__len__') and len(action) > 0:
            logger.info(f"Sample prediction: {action[0]}, info: {info}")
        else:
            logger.info(f"Sample prediction: {action}, info: {info}")
    except (TypeError, IndexError):
        logger.info(f"Sample prediction: {action}, info: {info}")
    
    return agent


def demo_security_agent(security_data):
    """Demonstrate security monitoring agent."""
    logger.info("=== Security Agent Demo ===")
    
    # Create environment
    env = SecurityMonitoringEnv(security_data)
    
    # Create agent
    agent = SecurityAgent({
        'algorithm': 'PPO',
        'learning_rate': 0.001,
        'verbose': 0
    })
    
    # Train agent (short training for demo)
    logger.info("Training security agent...")
    training_info = agent.train(env, total_timesteps=1000)
    logger.info(f"Training completed: {training_info}")
    
    # Evaluate agent
    logger.info("Evaluating security agent...")
    eval_metrics = agent.evaluate(env, n_episodes=3)
    logger.info(f"Evaluation metrics: {eval_metrics}")
    
    # Test prediction
    obs, _ = env.reset()
    action, info = agent.predict(obs)
    try:
        if hasattr(action, '__len__') and len(action) > 0:
            logger.info(f"Sample prediction: {action[0]}, info: {info}")
        else:
            logger.info(f"Sample prediction: {action}, info: {info}")
    except (TypeError, IndexError):
        logger.info(f"Sample prediction: {action}, info: {info}")
    
    return agent


def demo_integrated_system(occupancy_data, energy_data, security_data):
    """Demonstrate integrated system."""
    logger.info("=== Integrated System Demo ===")
    
    # Create integrated environment (using energy data as base)
    env = IntegratedBuildingEnv(energy_data, {
        'integration_weights': {
            'occupancy': 0.3,
            'energy': 0.4,
            'security': 0.3
        }
    })
    
    # Create integrated agent
    agent = IntegratedAgent({
        'algorithm': 'PPO',
        'learning_rate': 0.001,
        'verbose': 0,
        'integration_weights': {
            'occupancy': 0.3,
            'energy': 0.4,
            'security': 0.3
        }
    })
    
    # Train integrated agent (short training for demo)
    logger.info("Training integrated agent...")
    training_info = agent.train(env, total_timesteps=1000)
    logger.info(f"Training completed: {training_info}")
    
    # Evaluate agent
    logger.info("Evaluating integrated agent...")
    eval_metrics = agent.evaluate(env, n_episodes=3)
    logger.info(f"Evaluation metrics: {eval_metrics}")
    
    # Test prediction
    obs, _ = env.reset()
    action, info = agent.predict(obs)
    try:
        if hasattr(action, '__len__') and len(action) > 0:
            logger.info(f"Sample prediction: {action[0]}, info: {info}")
        else:
            logger.info(f"Sample prediction: {action}, info: {info}")
    except (TypeError, IndexError):
        logger.info(f"Sample prediction: {action}, info: {info}")
    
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
    
    return agent


def demo_model_persistence():
    """Demonstrate model saving and loading."""
    logger.info("=== Model Persistence Demo ===")
    
    # Create a simple agent
    agent = OccupancyAgent({'algorithm': 'PPO', 'verbose': 0})
    
    # Create a simple environment
    data_loader = DataLoader()
    abode_data = data_loader.load_abode_data()
    preprocessor = DataPreprocessor()
    processed_data = preprocessor.preprocess_abode_data(abode_data)
    feature_extractor = FeatureExtractor()
    features = feature_extractor.extract_occupancy_features(processed_data)
    scaled_data = preprocessor.scale_features(features, 'abode', method='standard')
    
    env = OccupancyMonitoringEnv(scaled_data)
    
    # Train agent
    agent.train(env, total_timesteps=500)
    
    # Save model
    os.makedirs("models", exist_ok=True)
    agent.save_model("models/demo_occupancy_agent")
    logger.info("Model saved successfully")
    
    # Load model
    new_agent = OccupancyAgent({'algorithm': 'PPO', 'verbose': 0})
    new_agent.load_model("models/demo_occupancy_agent")
    logger.info("Model loaded successfully")
    
    # Test loaded model
    obs, _ = env.reset()
    action, info = new_agent.predict(obs)
    try:
        if hasattr(action, '__len__') and len(action) > 0:
            logger.info(f"Loaded model prediction: {action[0]}")
        else:
            logger.info(f"Loaded model prediction: {action}")
    except (TypeError, IndexError):
        logger.info(f"Loaded model prediction: {action}")


def main():
    """Main demo function."""
    logger.info("Starting Smart Building AI System Demo")
    
    try:
        # Demo data processing
        occupancy_data, energy_data, security_data = demo_data_processing()
        
        # Demo individual agents
        occupancy_agent = demo_occupancy_agent(occupancy_data)
        energy_agent = demo_energy_agent(energy_data)
        
        # Demo security agent with reduced dataset
        security_agent = demo_security_agent(security_data)
        
        # Demo integrated system (without security for now)
        integrated_agent = demo_integrated_system(occupancy_data, energy_data, security_data)
        
        # Demo model persistence
        demo_model_persistence()
        
        logger.info("=== Demo Summary ===")
        logger.info("✅ Data processing completed")
        logger.info("✅ Occupancy agent trained and evaluated")
        logger.info("✅ Energy agent trained and evaluated")
        logger.info("✅ Security agent trained and evaluated")
        logger.info("✅ Integrated system trained and evaluated")
        logger.info("✅ Model persistence demonstrated")
        
        logger.info("\n🎉 Smart Building AI System Demo completed successfully!")
        logger.info("\nNext steps:")
        logger.info("1. Run individual training scripts for longer training")
        logger.info("2. Use the dashboard for real-time monitoring")
        logger.info("3. Explore the Jupyter notebooks for detailed analysis")
        logger.info("4. Customize configurations for your specific use case")
        
    except Exception as e:
        logger.error(f"Demo failed: {e}")
        raise


if __name__ == "__main__":
    main()
