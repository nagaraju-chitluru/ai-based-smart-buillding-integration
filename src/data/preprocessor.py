"""
Data preprocessing utilities for smart building datasets.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import logging

logger = logging.getLogger(__name__)


class DataPreprocessor:
    """Preprocess smart building data for ML/RL tasks."""
    
    def __init__(self):
        self.scalers = {}
        self.feature_columns = {}
        self.target_columns = {}
    
    def preprocess_abode_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Preprocess ABODE-Net data for occupancy detection."""
        logger.info("Preprocessing ABODE data")
        
        # Remove outliers
        df = self._remove_outliers(df, ['power_consumption', 'temperature', 'humidity'])
        
        # Add time features
        df = self._add_time_features(df)
        
        # Add rolling statistics
        df['power_ma_3h'] = df['power_consumption'].rolling(window=3, min_periods=1).mean()
        df['power_std_3h'] = df['power_consumption'].rolling(window=3, min_periods=1).std()
        df['power_ma_24h'] = df['power_consumption'].rolling(window=24, min_periods=1).mean()
        
        # Add lag features
        df['power_lag_1h'] = df['power_consumption'].shift(1)
        df['power_lag_24h'] = df['power_consumption'].shift(24)
        
        # Fill missing values
        df = df.ffill().bfill()
        
        # Store feature columns
        self.feature_columns['abode'] = [
            'power_consumption', 'temperature', 'humidity', 'hour', 'day_of_week',
            'power_ma_3h', 'power_std_3h', 'power_ma_24h', 'power_lag_1h', 'power_lag_24h'
        ]
        self.target_columns['abode'] = ['occupancy']
        
        return df
    
    def preprocess_energy_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Preprocess energy management data."""
        logger.info("Preprocessing energy data")
        
        # Remove outliers
        df = self._remove_outliers(df, ['hvac_energy', 'lighting_energy', 'total_energy'])
        
        # Add time features
        df = self._add_time_features(df)
        
        # Add energy efficiency metrics
        df['energy_efficiency'] = df['total_energy'] / (df['occupancy'] + 1)
        df['hvac_efficiency'] = df['hvac_energy'] / (df['outdoor_temp'].abs() + 1)
        
        # Add rolling statistics
        for col in ['hvac_energy', 'lighting_energy', 'total_energy']:
            df[f'{col}_ma_24h'] = df[col].rolling(window=24, min_periods=1).mean()
            df[f'{col}_ma_168h'] = df[col].rolling(window=168, min_periods=1).mean()  # Weekly
        
        # Add weather features
        df['temp_diff'] = df['outdoor_temp'] - 22  # Difference from comfort temperature
        df['humidity_norm'] = (df['humidity'] - 50) / 50  # Normalized humidity
        
        # Fill missing values
        df = df.ffill().bfill()
        
        # Store feature columns
        self.feature_columns['energy'] = [
            'hvac_energy', 'lighting_energy', 'outdoor_temp', 'humidity', 'occupancy',
            'hour', 'day_of_week', 'month', 'energy_efficiency', 'hvac_efficiency',
            'hvac_energy_ma_24h', 'lighting_energy_ma_24h', 'total_energy_ma_24h',
            'temp_diff', 'humidity_norm'
        ]
        self.target_columns['energy'] = ['total_energy']
        
        return df
    
    def preprocess_thermal_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Preprocess thermal sensor data."""
        logger.info("Preprocessing thermal data")
        
        # Downsample to hourly data for efficiency
        df_hourly = df.resample('H').mean()
        
        # Add thermal statistics
        thermal_cols = [col for col in df.columns if col.startswith('thermal_')]
        df_hourly['thermal_mean'] = df_hourly[thermal_cols].mean(axis=1)
        df_hourly['thermal_std'] = df_hourly[thermal_cols].std(axis=1)
        df_hourly['thermal_max'] = df_hourly[thermal_cols].max(axis=1)
        df_hourly['thermal_min'] = df_hourly[thermal_cols].min(axis=1)
        
        # Add thermal gradients
        df_hourly['thermal_gradient'] = df_hourly['thermal_max'] - df_hourly['thermal_min']
        
        # Add time features
        df_hourly = self._add_time_features(df_hourly)
        
        # Add occupancy features
        df_hourly['occupancy_ma_1h'] = df_hourly['occupancy'].rolling(window=1, min_periods=1).mean()
        df_hourly['occupancy_ma_24h'] = df_hourly['occupancy'].rolling(window=24, min_periods=1).mean()
        
        # Fill missing values
        df_hourly = df_hourly.fillna(method='ffill').fillna(method='bfill')
        
        # Store feature columns
        self.feature_columns['thermal'] = [
            'thermal_mean', 'thermal_std', 'thermal_max', 'thermal_min', 'thermal_gradient',
            'hour', 'day_of_week', 'occupancy_ma_1h', 'occupancy_ma_24h'
        ]
        self.target_columns['thermal'] = ['occupancy']
        
        return df_hourly
    
    def preprocess_security_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Preprocess security data."""
        logger.info("Preprocessing security data")
        
        # Add time features
        df = self._add_time_features(df)
        
        # Add security metrics
        df['security_events'] = df['access_events'] + df['anomalies'] + df['motion_detected']
        df['breach_risk'] = df['door_open'] + df['window_open'] + df['anomalies']
        
        # Add rolling statistics
        df['security_score_ma_1h'] = df['security_score'].rolling(window=60, min_periods=1).mean()
        df['security_events_ma_24h'] = df['security_events'].rolling(window=1440, min_periods=1).mean()
        
        # Add lag features
        df['security_score_lag_1h'] = df['security_score'].shift(60)
        df['security_score_lag_24h'] = df['security_score'].shift(1440)
        
        # Fill missing values
        df = df.ffill().bfill()
        
        # Store feature columns
        self.feature_columns['security'] = [
            'access_events', 'anomalies', 'motion_detected', 'door_open', 'window_open',
            'hour', 'day_of_week', 'security_events', 'breach_risk',
            'security_score_ma_1h', 'security_events_ma_24h',
            'security_score_lag_1h', 'security_score_lag_24h'
        ]
        self.target_columns['security'] = ['security_score']
        
        return df
    
    def _remove_outliers(self, df: pd.DataFrame, columns: List[str], 
                        method: str = 'iqr', factor: float = 1.5) -> pd.DataFrame:
        """Remove outliers from specified columns."""
        df_clean = df.copy()
        
        for col in columns:
            if col not in df.columns:
                continue
                
            if method == 'iqr':
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - factor * IQR
                upper_bound = Q3 + factor * IQR
                
                # Cap outliers instead of removing
                df_clean[col] = df_clean[col].clip(lower_bound, upper_bound)
            
            elif method == 'zscore':
                z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
                df_clean = df_clean[z_scores < factor]
        
        return df_clean
    
    def _add_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add time-based features."""
        df = df.copy()
        
        df['hour'] = df.index.hour
        df['day_of_week'] = df.index.dayofweek
        df['month'] = df.index.month
        df['day_of_year'] = df.index.dayofyear
        
        # Cyclical encoding
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        
        return df
    
    def scale_features(self, df: pd.DataFrame, dataset_name: str, 
                      method: str = 'standard') -> pd.DataFrame:
        """Scale features for ML/RL training."""
        if dataset_name not in self.feature_columns:
            raise ValueError(f"Unknown dataset: {dataset_name}")
        
        feature_cols = self.feature_columns[dataset_name]
        available_cols = [col for col in feature_cols if col in df.columns]
        
        if not available_cols:
            raise ValueError(f"No feature columns found for {dataset_name}")
        
        # Initialize scaler
        if method == 'standard':
            scaler = StandardScaler()
        elif method == 'minmax':
            scaler = MinMaxScaler()
        else:
            raise ValueError(f"Unknown scaling method: {method}")
        
        # Fit and transform
        df_scaled = df.copy()
        df_scaled[available_cols] = scaler.fit_transform(df[available_cols])
        
        # Store scaler
        self.scalers[dataset_name] = scaler
        
        logger.info(f"Scaled {len(available_cols)} features for {dataset_name}")
        
        return df_scaled
    
    def get_feature_columns(self, dataset_name: str) -> List[str]:
        """Get feature columns for a dataset."""
        return self.feature_columns.get(dataset_name, [])
    
    def get_target_columns(self, dataset_name: str) -> List[str]:
        """Get target columns for a dataset."""
        return self.target_columns.get(dataset_name, [])

