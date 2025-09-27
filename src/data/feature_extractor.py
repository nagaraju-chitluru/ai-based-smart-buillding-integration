"""
Feature extraction utilities for smart building data.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from scipy import stats
from scipy.signal import find_peaks
import logging

logger = logging.getLogger(__name__)


class FeatureExtractor:
    """Extract features from smart building data for RL tasks."""
    
    def __init__(self):
        self.feature_cache = {}
    
    def extract_occupancy_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract features for occupancy detection."""
        logger.info("Extracting occupancy features")
        
        features = pd.DataFrame(index=df.index)
        
        # Power consumption features
        if 'power_consumption' in df.columns:
            features['power_mean'] = df['power_consumption'].rolling(window=24, min_periods=1).mean()
            features['power_std'] = df['power_consumption'].rolling(window=24, min_periods=1).std()
            features['power_skew'] = df['power_consumption'].rolling(window=24, min_periods=1).skew()
            features['power_kurt'] = df['power_consumption'].rolling(window=24, min_periods=1).kurt()
            
            # Peak detection
            features['power_peaks'] = self._count_peaks(df['power_consumption'], window=24)
            
            # Energy consumption patterns
            features['power_trend'] = self._calculate_trend(df['power_consumption'], window=24)
            features['power_seasonality'] = self._calculate_seasonality(df['power_consumption'], period=24)
        
        # Temperature features
        if 'temperature' in df.columns:
            features['temp_mean'] = df['temperature'].rolling(window=24, min_periods=1).mean()
            features['temp_std'] = df['temperature'].rolling(window=24, min_periods=1).std()
            features['temp_range'] = df['temperature'].rolling(window=24, min_periods=1).max() - \
                                   df['temperature'].rolling(window=24, min_periods=1).min()
        
        # Humidity features
        if 'humidity' in df.columns:
            features['humidity_mean'] = df['humidity'].rolling(window=24, min_periods=1).mean()
            features['humidity_std'] = df['humidity'].rolling(window=24, min_periods=1).std()
        
        # Time-based features
        features = self._add_time_features(features)
        
        # Interaction features
        if 'power_consumption' in df.columns and 'temperature' in df.columns:
            features['power_temp_corr'] = df['power_consumption'].rolling(window=24, min_periods=1).corr(df['temperature'])
        
        # Fill missing values
        features = features.ffill().bfill()
        
        return features
    
    def extract_energy_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract features for energy optimization."""
        logger.info("Extracting energy features")
        
        features = pd.DataFrame(index=df.index)
        
        # Energy consumption features
        energy_cols = ['hvac_energy', 'lighting_energy', 'total_energy']
        for col in energy_cols:
            if col in df.columns:
                features[f'{col}_mean'] = df[col].rolling(window=24, min_periods=1).mean()
                features[f'{col}_std'] = df[col].rolling(window=24, min_periods=1).std()
                features[f'{col}_trend'] = self._calculate_trend(df[col], window=24)
                features[f'{col}_efficiency'] = df[col] / (df.get('occupancy', 1) + 1)
        
        # Weather features
        if 'outdoor_temp' in df.columns:
            features['temp_mean'] = df['outdoor_temp'].rolling(window=24, min_periods=1).mean()
            features['temp_std'] = df['outdoor_temp'].rolling(window=24, min_periods=1).std()
            features['temp_trend'] = self._calculate_trend(df['outdoor_temp'], window=24)
            
            # Temperature comfort zone
            features['temp_comfort_dev'] = np.abs(df['outdoor_temp'] - 22)
            features['temp_heating_needed'] = np.maximum(0, 18 - df['outdoor_temp'])
            features['temp_cooling_needed'] = np.maximum(0, df['outdoor_temp'] - 26)
        
        if 'humidity' in df.columns:
            features['humidity_mean'] = df['humidity'].rolling(window=24, min_periods=1).mean()
            features['humidity_std'] = df['humidity'].rolling(window=24, min_periods=1).std()
            features['humidity_comfort_dev'] = np.abs(df['humidity'] - 50)
        
        # Occupancy features
        if 'occupancy' in df.columns:
            features['occupancy_mean'] = df['occupancy'].rolling(window=24, min_periods=1).mean()
            features['occupancy_std'] = df['occupancy'].rolling(window=24, min_periods=1).std()
            features['occupancy_trend'] = self._calculate_trend(df['occupancy'], window=24)
        
        # Energy efficiency metrics
        if 'total_energy' in df.columns and 'occupancy' in df.columns:
            features['energy_per_occupant'] = df['total_energy'] / (df['occupancy'] + 1)
            features['energy_efficiency_score'] = 100 - (features['energy_per_occupant'] / features['energy_per_occupant'].rolling(window=168, min_periods=1).mean() * 100)
        
        # Time-based features
        features = self._add_time_features(features)
        
        # Fill missing values
        features = features.ffill().bfill()
        
        return features
    
    def extract_thermal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract features from thermal sensor data."""
        logger.info("Extracting thermal features")
        
        features = pd.DataFrame(index=df.index)
        
        # Thermal grid features
        thermal_cols = [col for col in df.columns if col.startswith('thermal_')]
        if thermal_cols:
            # Statistical features
            features['thermal_mean'] = df[thermal_cols].mean(axis=1)
            features['thermal_std'] = df[thermal_cols].std(axis=1)
            features['thermal_max'] = df[thermal_cols].max(axis=1)
            features['thermal_min'] = df[thermal_cols].min(axis=1)
            features['thermal_range'] = features['thermal_max'] - features['thermal_min']
            
            # Spatial features
            features['thermal_gradient'] = self._calculate_thermal_gradient(df[thermal_cols])
            features['thermal_hotspots'] = self._count_hotspots(df[thermal_cols])
            
            # Temporal features
            features['thermal_trend'] = self._calculate_trend(features['thermal_mean'], window=24)
            features['thermal_volatility'] = features['thermal_std'].rolling(window=24, min_periods=1).std()
        
        # Occupancy-related thermal features
        if 'occupancy' in df.columns and thermal_cols:
            features['thermal_occupancy_corr'] = features['thermal_mean'].rolling(window=24, min_periods=1).corr(df['occupancy'])
            features['thermal_occupancy_ratio'] = features['thermal_mean'] / (df['occupancy'] + 1)
        
        # Time-based features
        features = self._add_time_features(features)
        
        # Fill missing values
        features = features.ffill().bfill()
        
        return features
    
    def extract_security_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract features for security monitoring."""
        logger.info("Extracting security features")
        
        features = pd.DataFrame(index=df.index)
        
        # Security event features
        security_cols = ['access_events', 'anomalies', 'motion_detected', 'door_open', 'window_open']
        for col in security_cols:
            if col in df.columns:
                features[f'{col}_count'] = df[col].rolling(window=1440, min_periods=1).sum()  # 24h count
                features[f'{col}_rate'] = df[col].rolling(window=1440, min_periods=1).mean()  # 24h rate
                features[f'{col}_trend'] = self._calculate_trend(df[col], window=1440)
        
        # Security score features
        if 'security_score' in df.columns:
            features['security_score_mean'] = df['security_score'].rolling(window=1440, min_periods=1).mean()
            features['security_score_std'] = df['security_score'].rolling(window=1440, min_periods=1).std()
            features['security_score_trend'] = self._calculate_trend(df['security_score'], window=1440)
            features['security_score_min'] = df['security_score'].rolling(window=1440, min_periods=1).min()
        
        # Risk assessment features
        if 'anomalies' in df.columns and 'motion_detected' in df.columns:
            features['risk_score'] = df['anomalies'] * 10 + df['motion_detected'] * 5
            features['risk_trend'] = self._calculate_trend(features['risk_score'], window=1440)
        
        # Breach detection features
        if 'door_open' in df.columns and 'window_open' in df.columns:
            features['breach_events'] = df['door_open'] + df['window_open']
            features['breach_rate'] = features['breach_events'].rolling(window=1440, min_periods=1).mean()
        
        # Time-based features
        features = self._add_time_features(features)
        
        # Fill missing values
        features = features.ffill().bfill()
        
        return features
    
    def _count_peaks(self, series: pd.Series, window: int = 24) -> pd.Series:
        """Count peaks in a rolling window."""
        def count_peaks_in_window(x):
            if len(x) < 3:
                return 0
            peaks, _ = find_peaks(x, height=np.mean(x))
            return len(peaks)
        
        return series.rolling(window=window, min_periods=1).apply(count_peaks_in_window, raw=True)
    
    def _calculate_trend(self, series: pd.Series, window: int = 24) -> pd.Series:
        """Calculate trend using linear regression."""
        def linear_trend(x):
            if len(x) < 2:
                return 0
            y = np.arange(len(x))
            slope, _, _, _, _ = stats.linregress(y, x)
            return slope
        
        return series.rolling(window=window, min_periods=1).apply(linear_trend, raw=True)
    
    def _calculate_seasonality(self, series: pd.Series, period: int = 24) -> pd.Series:
        """Calculate seasonality component."""
        def seasonal_component(x):
            if len(x) < period:
                return 0
            try:
                # Simple seasonal decomposition
                trend = np.polyfit(range(len(x)), x, 1)[0] * np.arange(len(x)) + np.polyfit(range(len(x)), x, 1)[1]
                detrended = x - trend
                # Calculate seasonal pattern
                seasonal_values = []
                for i in range(period):
                    if i < len(detrended):
                        seasonal_values.append(detrended[i])
                if seasonal_values:
                    return np.std(seasonal_values)
                else:
                    return 0
            except:
                return 0
        
        return series.rolling(window=period*2, min_periods=1).apply(seasonal_component, raw=True)
    
    def _calculate_thermal_gradient(self, thermal_data: pd.DataFrame) -> pd.Series:
        """Calculate thermal gradient across the sensor grid."""
        # Reshape to 8x8 grid and calculate gradients
        def calc_gradient(row):
            if len(row) != 64:
                return 0
            grid = row.values.reshape(8, 8)
            # Calculate horizontal and vertical gradients
            h_grad = np.mean(np.abs(np.diff(grid, axis=1)))
            v_grad = np.mean(np.abs(np.diff(grid, axis=0)))
            return (h_grad + v_grad) / 2
        
        return thermal_data.apply(calc_gradient, axis=1)
    
    def _count_hotspots(self, thermal_data: pd.DataFrame, threshold: float = 2.0) -> pd.Series:
        """Count thermal hotspots above threshold."""
        def count_hotspots(row):
            if len(row) != 64:
                return 0
            mean_temp = row.mean()
            hotspots = (row > mean_temp + threshold).sum()
            return hotspots
        
        return thermal_data.apply(count_hotspots, axis=1)
    
    def _add_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add time-based features."""
        df = df.copy()
        
        df['hour'] = df.index.hour
        df['day_of_week'] = df.index.dayofweek
        df['month'] = df.index.month
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        df['is_business_hours'] = ((df['hour'] >= 9) & (df['hour'] <= 17)).astype(int)
        
        # Cyclical encoding
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        
        return df

