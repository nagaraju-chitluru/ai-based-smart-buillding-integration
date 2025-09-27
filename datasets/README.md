# Datasets for Smart Building AI System

This directory contains datasets for training and testing the smart building AI system.

## Available Datasets

### 1. ABODE-Net Dataset
- **Source**: High-resolution electrical power consumption data
- **Use**: Non-intrusive building occupancy detection
- **Download**: Available from research papers
- **Format**: CSV with timestamp, power consumption, occupancy labels

### 2. Real-World Energy Management Dataset
- **Source**: 6 years (2018-2023) of building energy data
- **Use**: Energy optimization and HVAC control
- **Download**: Available from research repositories
- **Format**: Multiple CSV files with energy meters, weather data

### 3. Privacy-Preserving Occupancy Detection
- **Source**: Thermal sensor data from educational facility
- **Use**: Occupancy detection using thermal imaging
- **Download**: Available from selectdataset.com
- **Format**: Temperature measurements from 8x8 infrared array

### 4. Building Performance Database
- **Source**: U.S. Department of Energy
- **Use**: Building energy benchmarking
- **Download**: Available from energy.gov
- **Format**: Anonymized building energy use intensity data

## Download Instructions

1. **ABODE-Net Dataset**:
   ```bash
   # Download from research paper repository
   wget [URL_TO_ABODE_NET_DATASET]
   ```

2. **Real-World Energy Management**:
   ```bash
   # Download from research repository
   wget [URL_TO_ENERGY_DATASET]
   ```

3. **Privacy-Preserving Occupancy**:
   ```bash
   # Download from selectdataset.com
   wget [URL_TO_THERMAL_DATASET]
   ```

4. **Building Performance Database**:
   ```bash
   # Download from energy.gov
   wget [URL_TO_BPD_DATASET]
   ```

## Data Processing

After downloading, run the data processing scripts:

```bash
python src/data/process_abode_data.py
python src/data/process_energy_data.py
python src/data/process_thermal_data.py
python src/data/process_bpd_data.py
```

## Data Structure

```
datasets/
├── raw/                      # Original downloaded files
├── processed/                # Cleaned and processed data
├── features/                 # Extracted features
└── splits/                   # Train/validation/test splits
```

## Notes

- All datasets are publicly available for research purposes
- Data processing scripts handle missing values, outliers, and format standardization
- Features are extracted for different ML/RL tasks
- Data splits ensure temporal consistency for time series tasks
