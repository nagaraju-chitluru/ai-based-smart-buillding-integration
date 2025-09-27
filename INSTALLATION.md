# Installation Guide

## Prerequisites

- Python 3.8 or higher
- pip package manager
- Git (for cloning the repository)

## Quick Installation

### 1. Clone the Repository

```bash
git clone <repository-url>
cd smart-building-ai
```

### 2. Create Virtual Environment (Recommended)

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Verify Installation

```bash
python demo.py
```

## Detailed Installation

### System Requirements

- **Operating System**: Windows 10+, macOS 10.14+, or Linux (Ubuntu 18.04+)
- **Python**: 3.8 or higher
- **Memory**: 8GB RAM minimum, 16GB recommended
- **Storage**: 2GB free space
- **GPU**: Optional but recommended for faster training

### Step-by-Step Installation

#### 1. Install Python

**Windows**:
- Download Python from [python.org](https://www.python.org/downloads/)
- Check "Add Python to PATH" during installation

**macOS**:
```bash
# Using Homebrew
brew install python

# Or download from python.org
```

**Linux (Ubuntu/Debian)**:
```bash
sudo apt update
sudo apt install python3 python3-pip python3-venv
```

#### 2. Clone the Repository

```bash
git clone https://github.com/your-username/smart-building-ai.git
cd smart-building-ai
```

#### 3. Set Up Virtual Environment

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Verify activation
which python  # Should point to venv/bin/python
```

#### 4. Install Dependencies

```bash
# Upgrade pip
pip install --upgrade pip

# Install requirements
pip install -r requirements.txt
```

#### 5. Install Additional Dependencies (Optional)

**For GPU support**:
```bash
# Install PyTorch with CUDA support
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

**For development**:
```bash
pip install pytest black flake8 jupyter
```

#### 6. Verify Installation

```bash
# Run demo
python demo.py

# Check imports
python -c "from src.data import DataLoader; print('Data module imported successfully')"
python -c "from src.environments import OccupancyMonitoringEnv; print('Environments module imported successfully')"
python -c "from src.agents import OccupancyAgent; print('Agents module imported successfully')"
```

## Docker Installation (Alternative)

### 1. Install Docker

- Download Docker Desktop from [docker.com](https://www.docker.com/products/docker-desktop)
- Follow installation instructions for your OS

### 2. Build Docker Image

```bash
# Create Dockerfile
cat > Dockerfile << EOF
FROM python:3.9-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

CMD ["python", "demo.py"]
EOF

# Build image
docker build -t smart-building-ai .
```

### 3. Run Docker Container

```bash
# Run container
docker run -it smart-building-ai

# Run with volume mount for data
docker run -it -v $(pwd)/datasets:/app/datasets smart-building-ai
```

## Troubleshooting

### Common Issues

#### 1. Import Errors

**Problem**: `ModuleNotFoundError: No module named 'src'`

**Solution**:
```bash
# Add src to Python path
export PYTHONPATH="${PYTHONPATH}:$(pwd)/src"

# Or run from project root
python -m src.demo
```

#### 2. Package Installation Failures

**Problem**: `pip install` fails with compilation errors

**Solution**:
```bash
# Install build tools
# Windows:
pip install --upgrade setuptools wheel

# macOS:
xcode-select --install

# Linux:
sudo apt install build-essential python3-dev
```

#### 3. Memory Issues

**Problem**: Out of memory during training

**Solution**:
```bash
# Reduce batch size in config
# Or use smaller datasets for testing
```

#### 4. GPU Issues

**Problem**: CUDA not found

**Solution**:
```bash
# Check CUDA installation
nvidia-smi

# Install CPU-only PyTorch
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

### Platform-Specific Issues

#### Windows

**Problem**: Long path issues

**Solution**:
```bash
# Enable long paths in Windows
git config --system core.longpaths true
```

**Problem**: PowerShell execution policy

**Solution**:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

#### macOS

**Problem**: SSL certificate issues

**Solution**:
```bash
# Update certificates
/Applications/Python\ 3.x/Install\ Certificates.command
```

**Problem**: Homebrew conflicts

**Solution**:
```bash
# Use system Python or pyenv
brew install pyenv
pyenv install 3.9.0
pyenv global 3.9.0
```

#### Linux

**Problem**: Permission denied

**Solution**:
```bash
# Use user install
pip install --user -r requirements.txt

# Or fix permissions
sudo chown -R $USER:$USER ~/.local
```

## Development Setup

### 1. Install Development Dependencies

```bash
pip install -r requirements.txt
pip install pytest black flake8 jupyter
```

### 2. Set Up Pre-commit Hooks

```bash
pip install pre-commit
pre-commit install
```

### 3. Configure IDE

**VS Code**:
- Install Python extension
- Set Python interpreter to virtual environment
- Configure linting and formatting

**PyCharm**:
- Open project in PyCharm
- Configure Python interpreter
- Set up code style and inspections

### 4. Run Tests

```bash
# Run all tests
pytest

# Run specific test
pytest tests/test_agents.py

# Run with coverage
pytest --cov=src
```

## Uninstallation

### Remove Virtual Environment

```bash
# Deactivate environment
deactivate

# Remove directory
rm -rf venv
```

### Remove Dependencies

```bash
# Uninstall packages
pip freeze > installed_packages.txt
pip uninstall -r installed_packages.txt -y
```

### Remove Project

```bash
# Remove project directory
rm -rf smart-building-ai
```

## Getting Help

### Documentation
- User Guide: `docs/USER_GUIDE.md`
- API Reference: `docs/API_REFERENCE.md`
- Configuration: `configs/default_config.yaml`

### Support
- GitHub Issues: Report bugs and request features
- Discussions: Ask questions and share ideas
- Wiki: Additional documentation and examples

### Community
- Join our Discord server
- Follow us on Twitter
- Star the repository on GitHub

## Next Steps

After successful installation:

1. **Run the demo**: `python demo.py`
2. **Explore data**: `jupyter notebook notebooks/01_data_exploration.ipynb`
3. **Train models**: `python experiments/train_occupancy_agent.py`
4. **Launch dashboard**: `python run_dashboard.py`
5. **Read documentation**: Start with `docs/USER_GUIDE.md`

## Version Information

- **Current Version**: 1.0.0
- **Python Compatibility**: 3.8+
- **Last Updated**: 2024
- **License**: MIT
