"""
Data loader for smart building datasets.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class DataLoader:
    """Load and manage smart building datasets."""
    
    def __init__(self, data_dir: str = "datasets"):
        self.data_dir = Path(data_dir)
        self.raw_dir = self.data_dir / "raw"
        self.processed_dir = self.data_dir / "processed"
        self.features_dir = self.data_dir / "features"
        self.splits_dir = self.data_dir / "splits"
        
        # Create directories if they don't exist
        for dir_path in [self.raw_dir, self.processed_dir, self.features_dir, self.splits_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
    
    def load_abode_data(self) -> pd.DataFrame:
        """Load ABODE-Net occupancy detection dataset."""
        file_path = self.raw_dir / "abode_data.csv"
        
        if not file_path.exists():
            logger.warning(f"ABODE data not found at {file_path}")
            return self._generate_synthetic_abode_data()
        
        df = pd.read_csv(file_path)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df.set_index('timestamp', inplace=True)
        
        return df
    
    def load_energy_data(self) -> pd.DataFrame:
        """Load real-world energy management dataset."""
        file_path = self.raw_dir / "energy_data.csv"
        
        if not file_path.exists():
            logger.warning(f"Energy data not found at {file_path}")
            return self._generate_synthetic_energy_data()
        
        df = pd.read_csv(file_path)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df.set_index('timestamp', inplace=True)
        
        return df
    
    def load_thermal_data(self) -> pd.DataFrame:
        """Load thermal sensor occupancy detection dataset."""
        file_path = self.raw_dir / "thermal_data.csv"
        
        if not file_path.exists():
            logger.warning(f"Thermal data not found at {file_path}")
            return self._generate_synthetic_thermal_data()
        
        df = pd.read_csv(file_path)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df.set_index('timestamp', inplace=True)
        
        return df
    
    def load_security_data(self) -> pd.DataFrame:
        """Load security and access control dataset."""
        file_path = self.raw_dir / "security_data.csv"
        
        if not file_path.exists():
            logger.warning(f"Security data not found at {file_path}")
            return self._generate_synthetic_security_data()
        
        df = pd.read_csv(file_path)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df.set_index('timestamp', inplace=True)
        
        return df
    
    def _generate_synthetic_abode_data(self) -> pd.DataFrame:
        """Generate synthetic ABODE-Net style data for testing."""
        logger.info("Generating synthetic ABODE data")
        
        # Generate 7 days of hourly data (for quick demo)
        dates = pd.date_range('2024-01-01', periods=7*24, freq='h')
        
        # Simulate power consumption patterns
        np.random.seed(42)
        base_power = 50  # Base power consumption
        occupancy_pattern = np.sin(np.arange(len(dates)) * 2 * np.pi / 24) * 20 + 30
        
        # Add noise and occupancy effects
        power_consumption = base_power + occupancy_pattern + np.random.normal(0, 5, len(dates))
        power_consumption = np.maximum(power_consumption, 10)  # Minimum power
        
        # Generate occupancy labels (0 or 1)
        occupancy = (occupancy_pattern > 25).astype(int)
        
        df = pd.DataFrame({
            'power_consumption': power_consumption,
            'occupancy': occupancy,
            'temperature': 20 + np.random.normal(0, 2, len(dates)),
            'humidity': 50 + np.random.normal(0, 10, len(dates))
        }, index=dates)
        
        return df
    
    def _generate_synthetic_energy_data(self) -> pd.DataFrame:
        """Generate synthetic energy management data."""
        logger.info("Generating synthetic energy data")
        
        # Generate 1 week of hourly data (for quick demo)
        dates = pd.date_range('2024-01-01', periods=7*24, freq='h')
        
        np.random.seed(42)
        
        # Simulate seasonal patterns
        seasonal = np.sin(np.arange(len(dates)) * 2 * np.pi / (365*24)) * 10
        daily = np.sin(np.arange(len(dates)) * 2 * np.pi / 24) * 5
        
        # HVAC energy consumption
        hvac_energy = 100 + seasonal + daily + np.random.normal(0, 10, len(dates))
        hvac_energy = np.maximum(hvac_energy, 20)
        
        # Lighting energy
        lighting_energy = 30 + daily * 0.5 + np.random.normal(0, 3, len(dates))
        lighting_energy = np.maximum(lighting_energy, 5)
        
        # Total energy
        total_energy = hvac_energy + lighting_energy + np.random.normal(50, 5, len(dates))
        
        # Weather data
        outdoor_temp = 15 + seasonal + np.random.normal(0, 3, len(dates))
        humidity = 60 + np.random.normal(0, 15, len(dates))
        humidity = np.clip(humidity, 20, 90)
        
        df = pd.DataFrame({
            'hvac_energy': hvac_energy,
            'lighting_energy': lighting_energy,
            'total_energy': total_energy,
            'outdoor_temp': outdoor_temp,
            'humidity': humidity,
            'occupancy': np.random.binomial(1, 0.3, len(dates))
        }, index=dates)
        
        return df
    
    def _generate_synthetic_thermal_data(self) -> pd.DataFrame:
        """Generate synthetic thermal sensor data."""
        logger.info("Generating synthetic thermal data")
        
        # Generate 1 week of data at 1Hz
        dates = pd.date_range('2024-01-01', periods=7*24*3600, freq='S')
        
        np.random.seed(42)
        
        # Simulate 8x8 thermal grid
        thermal_grid = np.random.normal(22, 2, (len(dates), 64))  # 64 sensors
        
        # Add occupancy heat signatures
        occupancy_mask = np.random.binomial(1, 0.1, len(dates))
        for i, occupied in enumerate(occupancy_mask):
            if occupied:
                # Add heat signature to random sensors
                heat_sensors = np.random.choice(64, size=np.random.randint(5, 15), replace=False)
                thermal_grid[i, heat_sensors] += np.random.normal(3, 1, len(heat_sensors))
        
        # Create DataFrame with thermal data
        columns = [f'thermal_{i}' for i in range(64)]
        df = pd.DataFrame(thermal_grid, index=dates, columns=columns)
        df['occupancy'] = occupancy_mask
        
        return df
    
    def _generate_synthetic_security_data(self) -> pd.DataFrame:
        """Generate synthetic security data."""
        logger.info("Generating synthetic security data")
        
        # Generate 1 day of data (for quick demo)
        dates = pd.date_range('2024-01-01', periods=24*60, freq='min')  # Minute frequency
        
        np.random.seed(42)
        
        # Simulate access events
        access_events = np.random.poisson(0.1, len(dates))  # Low frequency events
        
        # Simulate security anomalies
        anomalies = np.random.binomial(1, 0.01, len(dates))  # 1% anomaly rate
        
        # Simulate camera motion detection
        motion_detected = np.random.binomial(1, 0.05, len(dates))
        
        # Simulate door/window sensors
        door_open = np.random.binomial(1, 0.02, len(dates))
        window_open = np.random.binomial(1, 0.01, len(dates))
        
        df = pd.DataFrame({
            'access_events': access_events,
            'anomalies': anomalies,
            'motion_detected': motion_detected,
            'door_open': door_open,
            'window_open': window_open,
            'security_score': 100 - (anomalies * 20 + motion_detected * 5 + door_open * 10 + window_open * 15)
        }, index=dates)
        
        return df
    
    def save_processed_data(self, data: pd.DataFrame, name: str) -> None:
        """Save processed data to file."""
        file_path = self.processed_dir / f"{name}.csv"
        data.to_csv(file_path)
        logger.info(f"Saved processed data to {file_path}")
    
    def load_processed_data(self, name: str) -> pd.DataFrame:
        """Load processed data from file."""
        file_path = self.processed_dir / f"{name}.csv"
        
        if not file_path.exists():
            raise FileNotFoundError(f"Processed data not found: {file_path}")
        
        df = pd.read_csv(file_path, index_col=0)
        df.index = pd.to_datetime(df.index)
        
        return df

