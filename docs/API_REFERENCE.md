# API Reference

## Data Module

### DataLoader

```python
from src.data import DataLoader

# Initialize data loader
data_loader = DataLoader(data_dir="datasets")

# Load datasets
abode_data = data_loader.load_abode_data()
energy_data = data_loader.load_energy_data()
thermal_data = data_loader.load_thermal_data()
security_data = data_loader.load_security_data()

# Save/load processed data
data_loader.save_processed_data(data, "processed_abode")
processed_data = data_loader.load_processed_data("processed_abode")
```

### DataPreprocessor

```python
from src.data import DataPreprocessor

# Initialize preprocessor
preprocessor = DataPreprocessor()

# Preprocess different datasets
processed_abode = preprocessor.preprocess_abode_data(abode_data)
processed_energy = preprocessor.preprocess_energy_data(energy_data)
processed_thermal = preprocessor.preprocess_thermal_data(thermal_data)
processed_security = preprocessor.preprocess_security_data(security_data)

# Scale features
scaled_data = preprocessor.scale_features(processed_data, 'abode', method='standard')

# Get feature columns
feature_cols = preprocessor.get_feature_columns('abode')
target_cols = preprocessor.get_target_columns('abode')
```

### FeatureExtractor

```python
from src.data import FeatureExtractor

# Initialize feature extractor
feature_extractor = FeatureExtractor()

# Extract features for different tasks
occupancy_features = feature_extractor.extract_occupancy_features(processed_data)
energy_features = feature_extractor.extract_energy_features(processed_data)
thermal_features = feature_extractor.extract_thermal_features(processed_data)
security_features = feature_extractor.extract_security_features(processed_data)
```

## Environments Module

### OccupancyMonitoringEnv

```python
from src.environments import OccupancyMonitoringEnv

# Create environment
env = OccupancyMonitoringEnv(data, config={
    'prediction_horizon': 24,
    'reward_weights': {
        'accuracy': 1.0,
        'false_positive': -0.5,
        'false_negative': -1.0,
        'energy_efficiency': 0.3
    }
})

# Reset environment
obs, info = env.reset()

# Step through environment
action = 1  # Occupancy prediction (0 or 1)
obs, reward, terminated, truncated, info = env.step(action)

# Get metrics
metrics = env.get_metrics()
```

### EnergyOptimizationEnv

```python
from src.environments import EnergyOptimizationEnv

# Create environment
env = EnergyOptimizationEnv(data, config={
    'comfort_temp_range': (20, 24),
    'comfort_humidity_range': (40, 60),
    'max_energy_reduction': 0.3
})

# Reset environment
obs, info = env.reset()

# Step through environment
action = np.array([22.0, 0.8, 1.0, 1.0])  # [hvac_setpoint, lighting_level, hvac_mode, lighting_mode]
obs, reward, terminated, truncated, info = env.step(action)

# Get metrics
metrics = env.get_metrics()
```

### SecurityMonitoringEnv

```python
from src.environments import SecurityMonitoringEnv

# Create environment
env = SecurityMonitoringEnv(data, config={
    'security_threshold': 70.0,
    'alert_threshold': 50.0,
    'lockdown_threshold': 30.0
})

# Reset environment
obs, info = env.reset()

# Step through environment
action = np.array([1.0, 1.0, 0.5, 0.0])  # [alert_level, access_control, camera_activation, lockdown_status]
obs, reward, terminated, truncated, info = env.step(action)

# Get metrics
metrics = env.get_metrics()
```

### IntegratedBuildingEnv

```python
from src.environments import IntegratedBuildingEnv

# Create integrated environment
env = IntegratedBuildingEnv(data, config={
    'integration_weights': {
        'occupancy': 0.3,
        'energy': 0.4,
        'security': 0.3
    }
})

# Reset environment
obs, info = env.reset()

# Step through environment
action = np.array([1, 22.0, 0.8, 1.0, 1.0, 1.0, 1.0, 0.5, 0.0])  # Combined actions
obs, reward, terminated, truncated, info = env.step(action)

# Get metrics
metrics = env.get_metrics()
```

## Agents Module

### OccupancyAgent

```python
from src.agents import OccupancyAgent

# Create agent
agent = OccupancyAgent(config={
    'algorithm': 'PPO',
    'learning_rate': 0.001,
    'batch_size': 32
})

# Train agent
training_info = agent.train(env, total_timesteps=10000)

# Predict occupancy
action, info = agent.predict(observation)

# Evaluate agent
eval_metrics = agent.evaluate(env, n_episodes=10)
occupancy_metrics = agent.evaluate_occupancy_accuracy(env, n_episodes=10)

# Save/load model
agent.save_model("models/occupancy_agent")
agent.load_model("models/occupancy_agent")

# Analyze patterns
patterns = agent.analyze_prediction_patterns(env, n_episodes=5)
```

### EnergyAgent

```python
from src.agents import EnergyAgent

# Create agent
agent = EnergyAgent(config={
    'algorithm': 'SAC',
    'learning_rate': 0.001,
    'comfort_temp_range': (20, 24)
})

# Train agent
training_info = agent.train(env, total_timesteps=10000)

# Predict energy actions
action, info = agent.predict(observation)

# Evaluate agent
eval_metrics = agent.evaluate(env, n_episodes=10)
energy_metrics = agent.evaluate_energy_efficiency(env, n_episodes=10)

# Save/load model
agent.save_model("models/energy_agent")
agent.load_model("models/energy_agent")

# Analyze patterns
patterns = agent.analyze_energy_patterns(env, n_episodes=5)

# Get recommendations
recommendations = agent.get_energy_recommendations(current_conditions)
```

### SecurityAgent

```python
from src.agents import SecurityAgent

# Create agent
agent = SecurityAgent(config={
    'algorithm': 'PPO',
    'learning_rate': 0.001,
    'threat_detection_threshold': 0.7
})

# Train agent
training_info = agent.train(env, total_timesteps=10000)

# Predict security actions
action, info = agent.predict(observation)

# Evaluate agent
eval_metrics = agent.evaluate(env, n_episodes=10)
security_metrics = agent.evaluate_security_performance(env, n_episodes=10)

# Save/load model
agent.save_model("models/security_agent")
agent.load_model("models/security_agent")

# Analyze patterns
patterns = agent.analyze_security_patterns(env, n_episodes=5)

# Get recommendations
recommendations = agent.get_security_recommendations(current_conditions)

# Detect anomalies
anomalies, summary = agent.detect_anomalies(observations)
```

### IntegratedAgent

```python
from src.agents import IntegratedAgent

# Create integrated agent
agent = IntegratedAgent(config={
    'algorithm': 'PPO',
    'learning_rate': 0.001,
    'integration_weights': {
        'occupancy': 0.3,
        'energy': 0.4,
        'security': 0.3
    }
})

# Train sub-agents first
sub_agent_results = agent.train_sub_agents(env, total_timesteps=5000)

# Train integrated agent
training_info = agent.train(env, total_timesteps=20000)

# Predict integrated actions
action, info = agent.predict(observation)

# Evaluate agent
eval_metrics = agent.evaluate(env, n_episodes=10)
integrated_metrics = agent.evaluate_integrated_performance(env, n_episodes=10)

# Save/load model
agent.save_model("models/integrated_agent")
agent.load_model("models/integrated_agent")

# Get system recommendations
recommendations = agent.get_system_recommendations(current_conditions)

# Get sub-agent status
status = agent.get_sub_agent_status()

# Update integration weights
agent.set_integration_weights({'occupancy': 0.4, 'energy': 0.3, 'security': 0.3})
```

## Visualization Module

### SmartBuildingDashboard

```python
from src.visualization import SmartBuildingDashboard

# Create dashboard
dashboard = SmartBuildingDashboard(data)

# Run dashboard
dashboard.run(host='127.0.0.1', port=8050, debug=True)
```

## Configuration

### YAML Configuration

```yaml
# Load configuration from YAML file
import yaml

with open('configs/default_config.yaml', 'r') as f:
    config = yaml.safe_load(f)

# Use configuration
agent = OccupancyAgent(config['agents']['occupancy'])
env = OccupancyMonitoringEnv(data, config['environments']['occupancy'])
```

## Training Scripts

### Individual Agent Training

```bash
# Train occupancy agent
python experiments/train_occupancy_agent.py --timesteps 10000 --algorithm PPO

# Train energy agent
python experiments/train_energy_agent.py --timesteps 10000 --algorithm SAC

# Train security agent
python experiments/train_security_agent.py --timesteps 10000 --algorithm PPO
```

### Integrated System Training

```bash
# Train integrated system
python experiments/train_integrated_system.py --timesteps 20000 --train-sub-agents
```

## Examples

### Complete Training Pipeline

```python
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent / "src"))

from data import DataLoader, DataPreprocessor, FeatureExtractor
from environments import OccupancyMonitoringEnv
from agents import OccupancyAgent

# Load and preprocess data
data_loader = DataLoader()
abode_data = data_loader.load_abode_data()

preprocessor = DataPreprocessor()
processed_data = preprocessor.preprocess_abode_data(abode_data)

feature_extractor = FeatureExtractor()
features = feature_extractor.extract_occupancy_features(processed_data)

scaled_data = preprocessor.scale_features(features, 'abode', method='standard')

# Create environment and agent
env = OccupancyMonitoringEnv(scaled_data)
agent = OccupancyAgent()

# Train agent
training_info = agent.train(env, total_timesteps=10000)

# Evaluate agent
eval_metrics = agent.evaluate(env, n_episodes=10)
print(f"Evaluation metrics: {eval_metrics}")

# Save model
agent.save_model("models/occupancy_agent")
```

### Real-time Prediction

```python
# Load trained model
agent = OccupancyAgent()
agent.load_model("models/occupancy_agent")

# Make prediction
current_observation = np.array([50.0, 22.0, 55.0, 12, 1, 0.8, 0.2, 0.7, 0.6, 0.5])
action, info = agent.predict(current_observation)

print(f"Predicted occupancy: {action[0]}")
print(f"Confidence: {info.get('confidence', 'N/A')}")
```

### System Integration

```python
# Load integrated system
integrated_agent = IntegratedAgent()
integrated_agent.load_model("models/integrated_agent")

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

recommendations = integrated_agent.get_system_recommendations(current_conditions)
print(f"System recommendations: {recommendations}")
```
