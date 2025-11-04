# real_time_feature_engine.py
"""
REAL-TIME Feature Engine for OR Deployment
Computes features dynamically from streaming data for t+1-3min predictions
"""

import pandas as pd
import numpy as np
from pathlib import Path
import sys
import warnings
warnings.filterwarnings('ignore')

# Add parent directory to path
script_dir = Path(__file__).parent.absolute()
project_root = script_dir.parent
sys.path.insert(0, str(project_root))

import config

# Create new directories
config.REAL_TIME_MODELS_DIR.mkdir(exist_ok=True)
config.STREAMING_FEATURES_DIR.mkdir(exist_ok=True)
config.VALIDATION_REPORTS_DIR.mkdir(exist_ok=True)
config.DOCUMENTATION_DIR.mkdir(exist_ok=True)
config.REAL_TIME_SIMULATIONS_DIR.mkdir(exist_ok=True)

class RealTimeFeatureEngine:
    """
    Computes hypotension prediction features from real-time streaming data
    Uses past 60 seconds to predict next 1-3 minutes
    """
    
    def __init__(self, window_seconds=60, sampling_interval=5):
        self.window_seconds = window_seconds
        self.sampling_interval = sampling_interval
        self.samples_in_window = int(window_seconds / sampling_interval)  # 12 samples
        
        # Initialize buffer for real-time data
        self.data_buffer = {
            'time_seconds': [],
            'ART_MBP': [],
            'HR': [], 
            'ETCO2': []
        }
        
    def add_new_data(self, current_time, art_mbp, hr, etco2):
        """
        Add new real-time data point to the buffer
        """
        self.data_buffer['time_seconds'].append(current_time)
        self.data_buffer['ART_MBP'].append(art_mbp)
        self.data_buffer['HR'].append(hr)
        self.data_buffer['ETCO2'].append(etco2)
        
        # Keep only the most recent window
        if len(self.data_buffer['time_seconds']) > self.samples_in_window:
            for key in self.data_buffer:
                self.data_buffer[key] = self.data_buffer[key][-self.samples_in_window:]
    
    def compute_features(self):
        """
        Compute all features from the current 60-second window
        Returns feature vector for prediction
        """
        if len(self.data_buffer['time_seconds']) < self.samples_in_window * 0.7:
            return None, "Insufficient data in window"
        
        features = {}
        
        # Convert buffer to arrays for computation
        time_array = np.array(self.data_buffer['time_seconds'])
        map_array = np.array(self.data_buffer['ART_MBP'])
        hr_array = np.array(self.data_buffer['HR'])
        etco2_array = np.array(self.data_buffer['ETCO2'])
        
        # 1. Basic statistical features
        features.update(self._compute_basic_stats(map_array, 'ART_MBP'))
        features.update(self._compute_basic_stats(hr_array, 'HR'))
        features.update(self._compute_basic_stats(etco2_array, 'ETCO2'))
        
        # 2. Moving averages (10s and 30s)
        features.update(self._compute_moving_averages(map_array, 'ART_MBP'))
        features.update(self._compute_moving_averages(hr_array, 'HR'))
        
        # 3. Cardiovascular features
        features.update(self._compute_cardiovascular_features(map_array, hr_array, etco2_array))
        
        # 4. Cross-signal features
        features.update(self._compute_cross_signal_features(map_array, hr_array, etco2_array))
        
        # 5. Temporal features
        features.update(self._compute_temporal_features(time_array))
        
        return features, None
    def simulate_real_time_processing(self, patient_data, prediction_horizon=3, return_features=False):
        """
        Simulate real-time processing for a single patient
        Returns features and labels for training

        Args:
            patient_data: DataFrame with columns ['time_seconds', 'ART_MBP', 'HR', 'ETCO2', 'event_hypotension']
            prediction_horizon: minutes ahead to predict (default: 3 minutes)
            return_features: whether to return features or just count

        Returns:
            features_df: DataFrame of features for each valid time point
            labels_series: Series of corresponding labels
        """
        try:
            if patient_data.empty:
                return pd.DataFrame(), pd.Series()
            
            # Convert prediction horizon from minutes to data points
            # Assuming 5-second intervals, 3 minutes = 36 data points
            horizon_points = prediction_horizon * 12  # 12 points per minute
            
            # Ensure we have enough data points
            if len(patient_data) < horizon_points + 5:
                return pd.DataFrame(), pd.Series()
            
            features_list = []
            labels_list = []
            
            # Reset buffer for new patient simulation
            self.reset_buffer()
            
            # Process each time point that can have a future label
            for i in range(len(patient_data) - horizon_points):
                current_row = patient_data.iloc[i]
                
                # Add current data point to real-time buffer (simulating streaming)
                self.add_new_data(
                    current_row['time_seconds'],
                    current_row['ART_MBP'],
                    current_row['HR'],
                    current_row.get('ETCO2', np.nan)
                )
                
                # Compute features from current buffer (real-time simulation)
                features, error = self.compute_features()
                
                if features and error is None:
                    # Get label from future data point (prediction horizon)
                    future_idx = i + horizon_points
                    if future_idx < len(patient_data):
                        label = patient_data.iloc[future_idx]['event_hypotension']
                        
                        # Convert features dict to DataFrame row
                        feature_row = pd.DataFrame([features])
                        features_list.append(feature_row)
                        labels_list.append(label)
            
            if features_list:
                features_df = pd.concat(features_list, ignore_index=True)
                labels_series = pd.Series(labels_list, name='event_hypotension')
                
                print(f"    Generated {len(features_df)} training samples")
                
                if return_features:
                    return features_df, labels_series
                else:
                    return len(features_df)
            else:
                print("    No valid training samples generated")
                return pd.DataFrame(), pd.Series()
                
        except Exception as e:
            print(f"Error in real-time simulation: {e}")
            import traceback
            traceback.print_exc()
            return pd.DataFrame(), pd.Series()
    
    def _compute_basic_stats(self, data, prefix):
        """Compute basic statistical features"""
        valid_data = data[~np.isnan(data)]
        if len(valid_data) == 0:
            return {f'{prefix}_mean': np.nan, f'{prefix}_std': np.nan, 
                   f'{prefix}_min': np.nan, f'{prefix}_max': np.nan}
        
        return {
            f'{prefix}_mean': np.mean(valid_data),
            f'{prefix}_std': np.std(valid_data),
            f'{prefix}_min': np.min(valid_data),
            f'{prefix}_max': np.max(valid_data),
            f'{prefix}_median': np.median(valid_data),
            f'{prefix}_range': np.max(valid_data) - np.min(valid_data)
        }
    
    def _compute_moving_averages(self, data, prefix):
        """Compute moving averages for real-time data"""
        valid_data = data[~np.isnan(data)]
        features = {}
        
        # 10-second MA (last 2 samples)
        if len(valid_data) >= 2:
            features[f'{prefix}_ma_10s'] = np.mean(valid_data[-2:])
        else:
            features[f'{prefix}_ma_10s'] = np.nan
            
        # 30-second MA (last 6 samples)  
        if len(valid_data) >= 6:
            features[f'{prefix}_ma_30s'] = np.mean(valid_data[-6:])
        else:
            features[f'{prefix}_ma_30s'] = np.nan
            
        return features
    
    def _compute_cardiovascular_features(self, map_data, hr_data, etco2_data):
        """Compute cardiovascular physiology features"""
        features = {}
        
        valid_map = map_data[~np.isnan(map_data)]
        valid_hr = hr_data[~np.isnan(hr_data)]
        
        if len(valid_map) >= 3 and len(valid_hr) >= 3:
            mean_map = np.mean(valid_map)
            mean_hr = np.mean(valid_hr)
            features['rate_pressure_product'] = mean_hr * mean_map
            features['map_variability'] = np.std(valid_map) / mean_map if mean_map > 0 else np.nan
            features['hr_variability'] = np.std(valid_hr) / mean_hr if mean_hr > 0 else np.nan
        
        return features
    
    def _compute_cross_signal_features(self, map_data, hr_data, etco2_data):
        """Compute cross-signal relationship features"""
        features = {}
        
        # Rate of change features
        valid_map = map_data[~np.isnan(map_data)]
        valid_hr = hr_data[~np.isnan(hr_data)]
        
        if len(valid_map) >= 4:
            features['delta_map'] = valid_map[-1] - valid_map[0]
            features['delta_map_rate'] = features['delta_map'] / self.window_seconds
            
        if len(valid_hr) >= 4:
            features['delta_hr'] = valid_hr[-1] - valid_hr[0] 
            features['delta_hr_rate'] = features['delta_hr'] / self.window_seconds
            
        return features
    
    def _compute_temporal_features(self, time_array):
        """Compute temporal context features"""
        if len(time_array) == 0:
            return {'time_since_start_min': np.nan}
        
        surgery_start = np.min(time_array)
        current_time = np.max(time_array)
        return {'time_since_start_min': (current_time - surgery_start) / 60}
    
    def reset_buffer(self):
        """Reset the data buffer for new patient"""
        self.data_buffer = {
            'time_seconds': [],
            'ART_MBP': [],
            'HR': [],
            'ETCO2': []
        }
    

def test_real_time_engine():
    """Test the real-time feature engine"""
    print("Testing Real-Time Feature Engine...")
    
    engine = RealTimeFeatureEngine()
    
    # Simulate real-time data stream
    test_times = np.arange(0, 300, 5)  # 5-second intervals
    test_map = 75 + 10 * np.sin(test_times / 50)  # Simulated MAP
    test_hr = 70 + 5 * np.cos(test_times / 30)    # Simulated HR
    test_etco2 = 35 + 2 * np.sin(test_times / 40) # Simulated ETCO2
    
    predictions = []
    
    for i, (t, map_val, hr_val, etco2_val) in enumerate(zip(test_times, test_map, test_hr, test_etco2)):
        # Add new data point
        engine.add_new_data(t, map_val, hr_val, etco2_val)
        
        # Compute features once we have enough data
        if i >= 12:  # After 60 seconds of data
            features, error = engine.compute_features()
            if features:
                predictions.append({
                    'time_seconds': t,
                    'features_computed': len(features),
                    'map_current': map_val,
                    'hr_current': hr_val
                })
    
    print(f"✓ Real-time feature engine test:")
    print(f"  - Time points processed: {len(test_times)}")
    print(f"  - Predictions generated: {len(predictions)}")
    print(f"  - Prediction rate: {100 * len(predictions) / len(test_times):.1f}%")
    
    return len(predictions) > 0

if __name__ == "__main__":
    success = test_real_time_engine()
    if success:
        print("🎉 Real-time feature engine WORKS correctly!")
    else:
        print("❌ Real-time feature engine needs fixes!")