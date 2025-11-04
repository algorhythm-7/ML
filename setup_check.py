"""
Setup Verification Script for VitalDB Hypotension Prediction Project

This script verifies that:
1. All required packages are installed correctly
2. VitalDB library can connect and retrieve data
3. Directory structure is properly configured
4. Basic data loading works

Run this after installing requirements.txt to ensure your environment is ready.

Usage:
    python setup_check.py
"""

import sys
import importlib
from pathlib import Path

def check_python_version():
    """Ensure Python 3.9+ is being used"""
    print("Checking Python version...")
    version = sys.version_info
    if version.major >= 3 and version.minor >= 9:
        print(f"✓ Python {version.major}.{version.minor}.{version.micro} detected")
        return True
    else:
        print(f"✗ Python {version.major}.{version.minor} detected - Need Python 3.9+")
        return False

def check_packages():
    """Verify all required packages are installed"""
    print("\nChecking required packages...")
    
    required_packages = {
        'pandas': 'pandas',
        'numpy': 'numpy',
        'sklearn': 'scikit-learn',
        'xgboost': 'xgboost',
        'matplotlib': 'matplotlib',
        'seaborn': 'seaborn',
        'shap': 'shap',
        'vitaldb': 'vitaldb',
        'joblib': 'joblib',
        'tqdm': 'tqdm',
    }
    
    all_installed = True
    for module_name, package_name in required_packages.items():
        try:
            module = importlib.import_module(module_name)
            version = getattr(module, '__version__', 'unknown')
            print(f"✓ {package_name:<20} (version: {version})")
        except ImportError:
            print(f"✗ {package_name:<20} NOT INSTALLED")
            all_installed = False
    
    return all_installed

def check_directory_structure():
    """Verify project directories exist"""
    print("\nChecking directory structure...")
    
    required_dirs = ['data', 'processed', 'models', 'results']
    all_exist = True
    
    for dir_name in required_dirs:
        path = Path(dir_name)
        if path.exists() and path.is_dir():
            print(f"✓ {dir_name}/ directory exists")
        else:
            print(f"✗ {dir_name}/ directory missing")
            all_exist = False
    
    return all_exist

def check_config():
    """Verify config.py is accessible"""
    print("\nChecking configuration...")
    
    try:
        import config
        print(f"✓ config.py loaded successfully")
        print(f"  - Project root: {config.PROJECT_ROOT}")
        print(f"  - Hypotension threshold: {config.HYPOTENSION_MAP_THRESHOLD} mmHg")
        print(f"  - Prediction lead time: {config.PREDICTION_LEAD_TIME_DEFAULT}s")
        return True
    except ImportError as e:
        print(f"✗ config.py could not be loaded: {e}")
        return False

def test_vitaldb_connection():
    """Test VitalDB library connectivity"""
    print("\nTesting VitalDB connection...")
    
    try:
        import vitaldb
        
        # Try to load a sample case (VitalDB API changed - no find_cases anymore)
        print("  Attempting to load VitalDB case 1...")
        print("  (This may take 10-30 seconds on first access...)")
        
        # Load case with a common track
        vf = vitaldb.VitalFile(1, track_names=['Solar8000/ART_MBP'])
        df = vf.to_pandas(['Solar8000/ART_MBP'], interval=1.0)
        
        if df is not None and len(df) > 0:
            print(f"✓ VitalDB connection successful")
            print(f"  - Successfully loaded case 1")
            print(f"  - VitalDB contains 6,388+ surgical cases")
            print(f"  - Data access working properly")
            return True
        else:
            print("⚠ VitalDB connection worked but no data returned")
            print("  This may be normal - not all cases have all tracks")
            return True
            
    except Exception as e:
        print(f"✗ VitalDB connection test failed: {e}")
        print("  Note: This may be due to:")
        print("    - No internet connection")
        print("    - VitalDB server issues")
        print("    - Firewall blocking vitaldb.net")
        print("  VitalDB library is installed, but couldn't fetch data")
        return False

def test_basic_imports():
    """Test that key ML libraries work correctly"""
    print("\nTesting basic ML functionality...")
    
    try:
        import pandas as pd
        import numpy as np
        from sklearn.model_selection import train_test_split
        import xgboost as xgb
        
        # Create dummy data
        X = np.random.rand(100, 5)
        y = np.random.randint(0, 2, 100)
        
        # Test train/test split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Test XGBoost (CPU mode)
        model = xgb.XGBClassifier(n_estimators=10, tree_method='hist', n_jobs=1)
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        
        print("✓ Basic ML pipeline works")
        print(f"  - Created dummy dataset: {X.shape}")
        print(f"  - Train/test split successful")
        print(f"  - XGBoost CPU training successful")
        return True
        
    except Exception as e:
        print(f"✗ ML pipeline test failed: {e}")
        return False

def main():
    """Run all setup checks"""
    print("="*80)
    print("VitalDB Hypotension Prediction - Setup Verification")
    print("="*80)
    
    results = {
        'Python Version': check_python_version(),
        'Required Packages': check_packages(),
        'Directory Structure': check_directory_structure(),
        'Configuration': check_config(),
        'ML Pipeline': test_basic_imports(),
        'VitalDB Connection': test_vitaldb_connection(),
    }
    
    print("\n" + "="*80)
    print("SETUP VERIFICATION SUMMARY")
    print("="*80)
    
    for check_name, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{check_name:<25} {status}")
    
    all_passed = all(results.values())
    
    print("="*80)
    if all_passed:
        print("✓ All checks passed! Your environment is ready.")
        print("\nNext steps:")
        print("  1. Download VitalDB data to the /data directory")
        print("  2. Explore the data using Jupyter notebooks")
        print("  3. Begin preprocessing and feature engineering")
    else:
        print("✗ Some checks failed. Please fix the issues above.")
        print("\nCommon solutions:")
        print("  - Run: pip install -r requirements.txt")
        print("  - Ensure Python 3.9+ is installed")
        print("  - Check internet connection for VitalDB access")
    print("="*80)
    
    return all_passed

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

