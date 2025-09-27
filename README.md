# AI-Based Smart Building Integration System

A comprehensive reinforcement learning system for smart building management using the SINRGYM framework, focusing on occupancy monitoring, energy optimization, and security.

## Features

- **Occupancy Monitoring**: Real-time occupancy detection and prediction using thermal sensors and smart meter data
- **Energy Optimization**: Intelligent HVAC and lighting control to minimize energy consumption while maintaining comfort
- **Security System**: Anomaly detection and access control using reinforcement learning
- **Unified Environment**: Integrated simulation environment combining all building systems

## Project Structure

```
project/
├── src/
│   ├── environments/          # Gymnasium environments
│   ├── agents/               # RL agents for different tasks
│   ├── data/                 # Data processing and loading
│   ├── utils/                # Utility functions
│   └── visualization/        # Dashboard and plotting tools
├── datasets/                 # Downloaded datasets
├── experiments/              # Training scripts and experiments
├── notebooks/                # Jupyter notebooks for analysis
├── configs/                  # Configuration files
└── docs/                     # Documentation
```

## Installation

1. Clone the repository
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Download datasets (see `datasets/README.md` for instructions)

## Usage

### Training Individual Agents

```bash
# Occupancy monitoring agent
python experiments/train_occupancy_agent.py

# Energy optimization agent
python experiments/train_energy_agent.py

# Security agent
python experiments/train_security_agent.py
```

### Integrated System

```bash
# Train unified system
python experiments/train_integrated_system.py

# Run dashboard
python src/visualization/dashboard.py
```

## Datasets

This project uses several publicly available datasets:

- **ABODE-Net Dataset**: High-resolution electrical power consumption for occupancy detection
- **Real-World Energy Management Dataset**: 6 years of building energy data
- **Privacy-Preserving Occupancy Detection**: Thermal sensor data from educational facility
- **Building Performance Database**: DOE building energy use intensity data

## Framework

Built on SINRGYM framework for building energy optimization through reinforcement learning, providing:
- Consistent interface for training controllers
- Predefined benchmarks
- Experiment visualization
- Comprehensive documentation

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## License

MIT License

