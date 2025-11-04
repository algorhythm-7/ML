# improved_feature_engineering.py
"""
IMPROVED Feature Engineering for Better Hypotension Prediction
Adds more clinically meaningful features to help the model distinguish patterns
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
from real_time_feature_engine import RealTimeFeatureEngine

class ImprovedRealTimeFeatureEngine(RealTimeFeatureEngine):
    """
    Enhanced feature engine with more clinically predictive features
    """
    
    def __init__(self, window_seconds=60, sampling_interval=5):
        super().__init__(window_seconds, sampling_interval)
        
    def compute_enhanced_features(self):
        """
        Compute enhanced features with better predictive power
        """
        if len(self.data_buffer['time_seconds']) < self.samples_in_window * 0.7:
            return None, "Insufficient data in window"
        
        # Get basic features from parent
        features, error = self.compute_features()
        if error:
            return None, error
        
        # Convert buffer to arrays
        time_array = np.array(self.data_buffer['time_seconds'])
        map_array = np.array(self.data_buffer['ART_MBP'])
        hr_array = np.array(self.data_buffer['HR'])
        etco2_array = np.array(self.data_buffer['ETCO2'])
        
        # Remove NaN values for calculations
        valid_map = map_array[~np.isnan(map_array)]
        valid_hr = hr_array[~np.isnan(hr_array)]
        valid_etco2 = etco2_array[~np.isnan(etco2_array)]
        
        if len(valid_map) < 6 or len(valid_hr) < 6:
            return None, "Insufficient valid data"
        
        # ===== ENHANCED CLINICAL FEATURES =====
        
        # 1. TREND FEATURES (more predictive than static stats)
        features.update(self._compute_trend_features(valid_map, valid_hr, valid_etco2))
        
        # 2. PATTERN RECOGNITION FEATURES
        features.update(self._compute_pattern_features(valid_map, valid_hr))
        
        # 3. INTERACTION FEATURES  
        features.update(self._compute_interaction_features(valid_map, valid_hr, valid_etco2))
        
        # 4. VOLATILITY FEATURES
        features.update(self._compute_volatility_features(valid_map, valid_hr))
        
        return features, None
    
    def _compute_trend_features(self, map_data, hr_data, etco2_data):
        """Compute trend and slope features"""
        features = {}
        
        # Linear regression slopes (trend direction)
        if len(map_data) >= 6:
            time_indices = np.arange(len(map_data))
            map_slope = np.polyfit(time_indices, map_data, 1)[0]
            features['map_trend_slope'] = map_slope
            features['map_trend_strength'] = abs(map_slope) * 10  # Amplify for ML
        
        if len(hr_data) >= 6:
            time_indices = np.arange(len(hr_data))
            hr_slope = np.polyfit(time_indices, hr_data, 1)[0]
            features['hr_trend_slope'] = hr_slope
            features['hr_trend_strength'] = abs(hr_slope) * 10
        
        # Acceleration (change in trend)
        if len(map_data) >= 9:
            first_half = map_data[:len(map_data)//2]
            second_half = map_data[len(map_data)//2:]
            time_first = np.arange(len(first_half))
            time_second = np.arange(len(second_half))
            
            slope_first = np.polyfit(time_first, first_half, 1)[0]
            slope_second = np.polyfit(time_second, second_half, 1)[0]
            features['map_acceleration'] = slope_second - slope_first
        
        return features
    
    def _compute_pattern_features(self, map_data, hr_data):
        """Compute pattern recognition features"""
        features = {}
        
        # 1. DIP DETECTION - look for sudden drops
        if len(map_data) >= 8:
            # Recent vs historical comparison
            recent_map = map_data[-4:]  # Last 20 seconds
            historical_map = map_data[:-4]  # Previous 40 seconds
            
            if len(historical_map) > 0:
                recent_avg = np.mean(recent_map)
                historical_avg = np.mean(historical_map)
                dip_magnitude = historical_avg - recent_avg
                features['map_dip_magnitude'] = max(0, dip_magnitude)
                features['map_dip_ratio'] = recent_avg / historical_avg if historical_avg > 0 else 1.0
        
        # 2. VARIABILITY PATTERNS
        if len(map_data) >= 12:
            # Rolling standard deviation (variability change)
            rolling_std = pd.Series(map_data).rolling(window=6, min_periods=3).std().values
            if not np.all(np.isnan(rolling_std)):
                recent_variability = np.nanmean(rolling_std[-3:])
                historical_variability = np.nanmean(rolling_std[:-3])
                if historical_variability > 0:
                    features['map_variability_change'] = recent_variability / historical_variability
        
        # 3. HR-MAP DECOUPLING (important clinical sign)
        if len(map_data) >= 6 and len(hr_data) >= 6:
            # Normally HR and MAP move together, decoupling can indicate issues
            map_trend = np.polyfit(np.arange(len(map_data)), map_data, 1)[0]
            hr_trend = np.polyfit(np.arange(len(hr_data)), hr_data, 1)[0]
            
            # If MAP dropping but HR not increasing - concerning pattern
            if map_trend < -0.1 and hr_trend < 0.1:  # MAP dropping, HR flat/dropping
                features['hr_map_decoupling'] = 1.0
            else:
                features['hr_map_decoupling'] = 0.0
        
        return features
    
    def _compute_interaction_features(self, map_data, hr_data, etco2_data):
        """Compute interaction features between signals"""
        features = {}
        
        # 1. COMPENSATORY RESPONSE FEATURES
        if len(map_data) >= 6 and len(hr_data) >= 6:
            # How much is HR changing relative to MAP change?
            map_change = map_data[-1] - map_data[0]
            hr_change = hr_data[-1] - hr_data[0]
            
            if abs(map_change) > 1:  # Significant MAP change
                features['compensatory_response'] = hr_change / map_change
            else:
                features['compensatory_response'] = 0
        
        # 2. PRESSURE-RATE PRODUCT TRENDS
        if len(map_data) >= 6 and len(hr_data) >= 6:
            rpp_start = map_data[0] * hr_data[0]  # Rate-pressure product
            rpp_end = map_data[-1] * hr_data[-1]
            features['rpp_trend'] = rpp_end - rpp_start
        
        # 3. ETCO2-MAP RELATIONSHIP (cardiac output proxy)
        if len(map_data) >= 6 and len(etco2_data) >= 6:
            map_trend = np.polyfit(np.arange(len(map_data)), map_data, 1)[0]
            etco2_trend = np.polyfit(np.arange(len(etco2_data)), etco2_data, 1)[0]
            
            # Both dropping can indicate decreased cardiac output
            if map_trend < -0.1 and etco2_trend < -0.1:
                features['co_decrease_indicator'] = 1.0
            else:
                features['co_decrease_indicator'] = 0.0
        
        return features
    
    def _compute_volatility_features(self, map_data, hr_data):
        """Compute volatility and stability features"""
        features = {}
        
        # 1. RECENT VOLATILITY SPIKES
        if len(map_data) >= 12:
            # Compare recent vs historical volatility
            recent_std = np.std(map_data[-6:])
            historical_std = np.std(map_data[:-6])
            
            if historical_std > 0:
                volatility_ratio = recent_std / historical_std
                features['map_volatility_spike'] = volatility_ratio
        
        # 2. INSTABILITY INDEX
        if len(map_data) >= 8:
            # Measure how "jumpy" the signal is
            differences = np.diff(map_data)
            instability = np.mean(np.abs(differences))
            features['map_instability'] = instability
        
        # 3. SIGNAL QUALITY INDICATORS
        if len(map_data) >= 10:
            # Detect potential artifact patterns
            max_jump = np.max(np.abs(np.diff(map_data)))
            features['potential_artifact'] = 1.0 if max_jump > 20 else 0.0
        
        return features

def get_enhanced_feature_names():
    """Get enhanced feature names"""
    base_features = [
        'ART_MBP_mean', 'ART_MBP_std', 'ART_MBP_min', 'ART_MBP_max', 'ART_MBP_median', 'ART_MBP_range',
        'ART_MBP_ma_10s', 'ART_MBP_ma_30s',
        'HR_mean', 'HR_std', 'HR_min', 'HR_max', 'HR_median', 'HR_range', 
        'HR_ma_10s', 'HR_ma_30s',
        'ETCO2_mean', 'ETCO2_std', 'ETCO2_min', 'ETCO2_max', 'ETCO2_median', 'ETCO2_range',
        'rate_pressure_product', 'map_variability', 'hr_variability',
        'delta_map', 'delta_map_rate', 'delta_hr', 'delta_hr_rate',
        'time_since_start_min'
    ]
    
    enhanced_features = [
        # Trend features
        'map_trend_slope', 'map_trend_strength', 'hr_trend_slope', 'hr_trend_strength', 
        'map_acceleration',
        
        # Pattern features  
        'map_dip_magnitude', 'map_dip_ratio', 'map_variability_change', 'hr_map_decoupling',
        
        # Interaction features
        'compensatory_response', 'rpp_trend', 'co_decrease_indicator',
        
        # Volatility features
        'map_volatility_spike', 'map_instability', 'potential_artifact'
    ]
    
    return base_features + enhanced_features

def test_enhanced_features():
    """Test the enhanced feature engine"""
    print("🧪 Testing Enhanced Feature Engine...")
    
    engine = ImprovedRealTimeFeatureEngine()
    
    # Simulate a hypotensive pattern: gradual MAP drop with inadequate HR response
    test_times = np.arange(0, 300, 5)
    
    # Simulate MAP gradually dropping from 80 to 55
    test_map = 80 - 0.15 * test_times + 2 * np.sin(test_times / 20)
    
    # Simulate inadequate HR response (should increase but doesn't)
    test_hr = 70 + 0.02 * test_times + 1 * np.cos(test_times / 25)
    
    test_etco2 = 35 - 0.05 * test_times + 1 * np.sin(test_times / 30)
    
    enhanced_features_list = []
    
    for i, (t, map_val, hr_val, etco2_val) in enumerate(zip(test_times, test_map, test_hr, test_etco2)):
        engine.add_new_data(t, map_val, hr_val, etco2_val)
        
        if i >= 12:  # After 60 seconds of data
            features, error = engine.compute_enhanced_features()
            if features:
                enhanced_features_list.append(features)
    
    print(f"✓ Enhanced feature engine test:")
    print(f"  - Generated {len(enhanced_features_list)} feature sets")
    print(f"  - Total features: {len(enhanced_features_list[0]) if enhanced_features_list else 0}")
    
    # Show some key enhanced features
    if enhanced_features_list:
        sample_features = enhanced_features_list[-1]
        print(f"  - Sample enhanced features:")
        for key in ['map_trend_slope', 'map_dip_magnitude', 'hr_map_decoupling', 'compensatory_response']:
            if key in sample_features:
                print(f"    {key}: {sample_features[key]:.3f}")
    
    return len(enhanced_features_list) > 0

if __name__ == "__main__":
    success = test_enhanced_features()
    if success:
        print("🎉 Enhanced feature engine WORKS!")
        print(f"📊 Total features: {len(get_enhanced_feature_names())}")
    else:
        print("❌ Enhanced feature engine needs fixes!")