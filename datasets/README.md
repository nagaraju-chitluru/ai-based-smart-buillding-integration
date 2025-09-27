# Datasets for Smart Building AI System

This directory contains datasets for training and testing the smart building AI system.

## Available Datasets

### 1. ABODE-Net Dataset
- **Source**: GitHub repository with smart meter data
- **Use**: Non-intrusive building occupancy detection
- **Download**: https://github.com/zhiruiluo/abode_net
- **Format**: Smart meter data with occupancy labels
- **Alternative**: ECO Dataset (https://tokhub.github.io/dbecd/)

### 2. Real-World Energy Management Dataset
- **Source**: NREL ResStock and EIA CBECS
- **Use**: Energy optimization and HVAC control
- **Download**: 
  - ResStock: https://resstock.nrel.gov/datasets
  - CBECS: https://www.eia.gov/consumption/commercial/
- **Format**: Timeseries energy consumption data

### 3. Privacy-Preserving Occupancy Detection
- **Source**: Thermal sensor data from educational facility
- **Use**: Occupancy detection using thermal imaging
- **Download**: https://selectdataset.com/thermal-occupancy-detection
- **Format**: Temperature measurements from 8x8 infrared array
- **Note**: May require registration

### 4. Building Performance Database
- **Source**: U.S. Department of Energy / Lawrence Berkeley National Laboratory
- **Use**: Building energy benchmarking
- **Download**: 
  - https://energy.gov/eere/buildings/building-performance-database
  - https://buildings.lbl.gov/cbs/bpd
- **Format**: Anonymized building energy use intensity data

### 5. Security and Access Control Datasets
- **Source**: Various research institutions and security companies
- **Use**: Security monitoring, anomaly detection, access control
- **Download**: 
  - UNSW-NB15: https://www.unsw.adfa.edu.au/unsw-canberra-cyber/cybersecurity/ADFA-NB15-Datasets/
  - KDD Cup 1999: https://kdd.ics.uci.edu/databases/kddcup99/kddcup99.html
  - CICIDS2017: https://www.unb.ca/cic/datasets/ids-2017.html
- **Format**: Network traffic, access logs, security events
- **Note**: Some datasets may require registration or approval

## Download Instructions

1. **ABODE-Net Dataset**:
   ```bash
   # Download from GitHub repository
   git clone https://github.com/zhiruiluo/abode_net.git
   # Or download the ECO dataset (used by ABODE-Net)
   # Visit: https://tokhub.github.io/dbecd/
   ```

2. **Real-World Energy Management**:
   ```bash
   # Download from NREL ResStock
   # Visit: https://resstock.nrel.gov/datasets
   # Or download from EIA CBECS
   # Visit: https://www.eia.gov/consumption/commercial/
   ```

3. **Privacy-Preserving Occupancy**:
   ```bash
   # Download from selectdataset.com
   # Visit: https://selectdataset.com/thermal-occupancy-detection
   # Note: May require registration
   ```

4. **Building Performance Database**:
   ```bash
   # Download from DOE Building Performance Database
   # Visit: https://energy.gov/eere/buildings/building-performance-database
   # Or: https://buildings.lbl.gov/cbs/bpd
   ```

5. **Security and Access Control Datasets**:
   ```bash
   # Download UNSW-NB15 dataset
   # Visit: https://www.unsw.adfa.edu.au/unsw-canberra-cyber/cybersecurity/ADFA-NB15-Datasets/
   
   # Download KDD Cup 1999 dataset
   # Visit: https://kdd.ics.uci.edu/databases/kddcup99/kddcup99.html
   
   # Download CICIDS2017 dataset
   # Visit: https://www.unb.ca/cic/datasets/ids-2017.html
   ```

## Data Processing

After downloading, run the data processing scripts:

```bash
python src/data/process_abode_data.py
python src/data/process_energy_data.py
python src/data/process_thermal_data.py
python src/data/process_bpd_data.py
python src/data/process_security_data.py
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
- Some datasets may require registration or approval for access
- Always check licensing terms and usage restrictions before downloading

## Quick Start with Real Data

1. **Download one dataset** (start with ABODE-Net for occupancy detection):
   ```bash
   git clone https://github.com/zhiruiluo/abode_net.git
   ```

2. **Place data in the correct directory**:
   ```bash
   cp abode_net/data/* datasets/raw/
   ```

3. **Run the demo with real data**:
   ```bash
   python demo.py
   ```

The system will automatically detect and use real data instead of synthetic data when available.
