# User Guide: Smart Building AI System

## Overview

The Smart Building AI System is a comprehensive reinforcement learning framework for intelligent building management. It integrates occupancy monitoring, energy optimization, and security systems using the SINRGYM framework.

## Quick Start

### 1. Installation

```bash
# Clone the repository
git clone <repository-url>
cd smart-building-ai

# Install dependencies
pip install -r requirements.txt
```

### 2. Run Demo

```bash
# Run the complete demo
python demo.py
```

### 3. Explore Data

```bash
# Start Jupyter notebook
jupyter notebook notebooks/01_data_exploration.ipynb
```

## System Components

### 1. Occupancy Monitoring

**Purpose**: Detect and predict building occupancy using power consumption and sensor data.

**Key Features**:
- Real-time occupancy prediction
- Power consumption analysis
- Thermal sensor integration
- High accuracy detection

**Usage**:
```python
from src.agents import OccupancyAgent
from src.environments import OccupancyMonitoringEnv

# Create and train agent
agent = OccupancyAgent({'algorithm': 'PPO'})
env = OccupancyMonitoringEnv(data)
agent.train(env, total_timesteps=10000)

# Make predictions
action, info = agent.predict(observation)
```

### 2. Energy Optimization

**Purpose**: Optimize HVAC and lighting systems to minimize energy consumption while maintaining comfort.

**Key Features**:
- HVAC control optimization
- Lighting management
- Comfort zone maintenance
- Energy savings tracking

**Usage**:
```python
from src.agents import EnergyAgent
from src.environments import EnergyOptimizationEnv

# Create and train agent
agent = EnergyAgent({'algorithm': 'SAC'})
env = EnergyOptimizationEnv(data)
agent.train(env, total_timesteps=10000)

# Get energy recommendations
recommendations = agent.get_energy_recommendations(current_conditions)
```

### 3. Security Monitoring

**Purpose**: Detect security threats and manage access control systems.

**Key Features**:
- Threat detection
- Access control management
- Anomaly detection
- Security event analysis

**Usage**:
```python
from src.agents import SecurityAgent
from src.environments import SecurityMonitoringEnv

# Create and train agent
agent = SecurityAgent({'algorithm': 'PPO'})
env = SecurityMonitoringEnv(data)
agent.train(env, total_timesteps=10000)

# Detect anomalies
anomalies, summary = agent.detect_anomalies(observations)
```

### 4. Integrated System

**Purpose**: Coordinate all building systems for optimal performance.

**Key Features**:
- Multi-system coordination
- Conflict resolution
- Unified control interface
- Performance optimization

**Usage**:
```python
from src.agents import IntegratedAgent
from src.environments import IntegratedBuildingEnv

# Create and train integrated agent
agent = IntegratedAgent({
    'integration_weights': {
        'occupancy': 0.3,
        'energy': 0.4,
        'security': 0.3
    }
})
env = IntegratedBuildingEnv(data)
agent.train(env, total_timesteps=20000)

# Get system recommendations
recommendations = agent.get_system_recommendations(current_conditions)
```

## Training Your Models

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

### Custom Training

```python
# Custom training configuration
config = {
    'algorithm': 'PPO',
    'learning_rate': 0.001,
    'batch_size': 32,
    'epochs': 100
}

agent = OccupancyAgent(config)
agent.train(env, total_timesteps=50000)
```

## Configuration

### YAML Configuration

Edit `configs/default_config.yaml` to customize:

```yaml
# Agent settings
agents:
  occupancy:
    algorithm: "PPO"
    learning_rate: 0.001
    batch_size: 32
    
  energy:
    algorithm: "SAC"
    learning_rate: 0.001
    
  security:
    algorithm: "PPO"
    learning_rate: 0.001

# Environment settings
environments:
  occupancy:
    prediction_horizon: 24
    reward_weights:
      accuracy: 1.0
      false_positive: -0.5
      
  energy:
    comfort_temp_range: [20, 24]
    max_energy_reduction: 0.3
```

### Runtime Configuration

```python
# Override configuration at runtime
agent = OccupancyAgent({
    'algorithm': 'PPO',
    'learning_rate': 0.0005,  # Custom learning rate
    'batch_size': 64,         # Custom batch size
    'verbose': 1              # Enable verbose output
})
```

## Data Management

### Loading Your Data

```python
from src.data import DataLoader

# Initialize data loader
data_loader = DataLoader(data_dir="your_data_directory")

# Load your data
your_data = data_loader.load_abode_data()  # or load_energy_data(), etc.
```

### Data Preprocessing

```python
from src.data import DataPreprocessor, FeatureExtractor

# Preprocess data
preprocessor = DataPreprocessor()
processed_data = preprocessor.preprocess_abode_data(raw_data)

# Extract features
feature_extractor = FeatureExtractor()
features = feature_extractor.extract_occupancy_features(processed_data)

# Scale features
scaled_data = preprocessor.scale_features(features, 'abode', method='standard')
```

## Monitoring and Visualization

### Dashboard

```python
from src.visualization import SmartBuildingDashboard

# Create and run dashboard
dashboard = SmartBuildingDashboard(data)
dashboard.run(host='127.0.0.1', port=8050)
```

### Jupyter Notebooks

- `notebooks/01_data_exploration.ipynb`: Data analysis and visualization
- `notebooks/02_model_training.ipynb`: Model training and evaluation
- `notebooks/03_system_integration.ipynb`: Integrated system analysis

## Evaluation and Metrics

### Occupancy Metrics

- **Accuracy**: Overall prediction accuracy
- **Precision**: True positive rate
- **Recall**: Sensitivity
- **F1-Score**: Harmonic mean of precision and recall

### Energy Metrics

- **Energy Savings**: Percentage reduction in energy consumption
- **Comfort Score**: Maintenance of comfort conditions
- **Energy Efficiency**: Ratio of actual to baseline consumption

### Security Metrics

- **Threat Detection Rate**: Percentage of threats detected
- **False Alarm Rate**: Percentage of false alarms
- **Response Time**: Time to detect and respond to threats

### Integrated Metrics

- **System Coordination**: Effectiveness of multi-system coordination
- **Overall Performance**: Weighted combination of all metrics
- **Stability**: Consistency of system performance

## Troubleshooting

### Common Issues

1. **Import Errors**
   ```bash
   # Ensure src is in Python path
   export PYTHONPATH="${PYTHONPATH}:$(pwd)/src"
   ```

2. **Memory Issues**
   ```python
   # Reduce batch size
   config = {'batch_size': 16}
   ```

3. **Training Convergence**
   ```python
   # Adjust learning rate
   config = {'learning_rate': 0.0001}
   ```

### Performance Optimization

1. **GPU Acceleration**
   ```python
   # Enable GPU if available
   config = {'device': 'cuda'}
   ```

2. **Parallel Training**
   ```python
   # Use multiple workers
   config = {'num_workers': 4}
   ```

3. **Model Optimization**
   ```python
   # Use more efficient algorithms
   config = {'algorithm': 'SAC'}  # For continuous actions
   ```

## Advanced Usage

### Custom Environments

```python
class CustomBuildingEnv(gym.Env):
    def __init__(self, data, config):
        super().__init__()
        # Your custom implementation
        
    def step(self, action):
        # Your custom step logic
        return observation, reward, terminated, truncated, info
```

### Custom Agents

```python
class CustomAgent(BaseAgent):
    def __init__(self, config):
        super().__init__(config)
        # Your custom implementation
        
    def build_model(self, observation_space, action_space):
        # Your custom model
        return model
```

### Integration with External Systems

```python
# Connect to building management system
def get_building_data():
    # Your data retrieval logic
    return building_data

# Real-time prediction
def predict_occupancy():
    data = get_building_data()
    action, info = agent.predict(data)
    return action, info
```

## Best Practices

### 1. Data Quality
- Ensure clean, consistent data
- Handle missing values appropriately
- Validate data ranges and types

### 2. Model Training
- Start with smaller datasets for testing
- Use validation sets for hyperparameter tuning
- Monitor training progress and metrics

### 3. System Integration
- Test individual components before integration
- Use gradual rollout for production deployment
- Monitor system performance continuously

### 4. Security
- Encrypt sensitive data
- Implement access controls
- Regular security audits

## Support and Contributing

### Getting Help
- Check the API reference: `docs/API_REFERENCE.md`
- Review example notebooks
- Run the demo script for quick start

### Contributing
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

### Reporting Issues
- Use GitHub issues for bug reports
- Include system information and error logs
- Provide minimal reproduction examples

## License

This project is licensed under the MIT License. See LICENSE file for details.
