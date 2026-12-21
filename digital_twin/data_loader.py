# digital_twin/data_loader.py
import pandas as pd
import numpy as np
import os

def parse_datetime_robust(df, col_name):
    """
    Parse datetime columns with mixed formats.
    """
    # Try multiple formats
    formats = [
        '%Y-%m-%d %I:%M:%S%p',      # 2022-02-13 08:29:58am
        '%Y-%m-%d %I:%M:%S %p',     # 2022-02-13 08:29:58 am
        '%Y-%m-%d %H:%M:%S',        # 2022-02-13 08:29:58
        '%Y-%m-%d %I:%M%p',         # 2022-02-13 08:29am
        '%d-%m-%Y %H:%M:%S',        # 13-02-2022 08:29:58
        '%m/%d/%Y %H:%M:%S',        # 02/13/2022 08:29:58
    ]
    
    for fmt in formats:
        try:
            return pd.to_datetime(df[col_name], format=fmt, errors='raise')
        except:
            continue
    
    # If all fail, use pandas' flexible parser
    try:
        return pd.to_datetime(df[col_name], errors='coerce')
    except:
        return None

def load_and_merge_data():
    """
    Load and merge the real datasets.
    """
    data_path = 'data/raw/'
    
    # ============================================================
    # 1. Load DPU-ALDOSKI (High-Freq Energy Data)
    # ============================================================
    dpu_file = None
    for f in os.listdir(data_path):
        if 'DPU' in f or 'ALDOSKI' in f:
            dpu_file = f
            break
    
    if dpu_file:
        dpu_df = pd.read_csv(os.path.join(data_path, dpu_file))
        print(f"✅ Loaded DPU-ALDOSKI: {dpu_df.shape}")
        
        # Find timestamp column
        time_cols = [col for col in dpu_df.columns if 'Date_Time' in col or 'Date-Time' in col or 'datetime' in col.lower()]
        
        if time_cols:
            time_col = time_cols[0]
            print(f"   Using '{time_col}' as timestamp column")
            
            # Parse datetime with mixed formats
            dpu_df['timestamp'] = parse_datetime_robust(dpu_df, time_col)
            
            # Check for failed parsing
            failed_count = dpu_df['timestamp'].isna().sum()
            if failed_count > 0:
                print(f"   ⚠️ {failed_count} rows failed to parse. Dropping them.")
                dpu_df = dpu_df.dropna(subset=['timestamp'])
            
            # Sort by timestamp
            dpu_df = dpu_df.sort_values('timestamp')
            print(f"   ✅ Parsed timestamps: {dpu_df['timestamp'].min()} to {dpu_df['timestamp'].max()}")
        else:
            print("   ⚠️ No time column found. Creating dummy timestamp.")
            dpu_df['timestamp'] = pd.date_range(start='2024-01-01', periods=len(dpu_df), freq='30S')
        
        # Resample to hourly (optional - comment out if you want to keep original frequency)
        print("   🔄 Resampling to hourly...")
        dpu_df.set_index('timestamp', inplace=True)
        dpu_hourly = dpu_df.resample('H').agg({
            'Voltage': 'mean',
            'Current': 'mean',
            'Power': 'mean',
            'Frequency': 'mean',
            'Energy': 'mean',
            'Power_Factor': 'mean',
            'Temperature': 'mean',
            'Humidity': 'mean'
        }).reset_index()
        print(f"   ✅ Resampled to {len(dpu_hourly)} hourly records")
        dpu_processed = dpu_hourly
    else:
        print("❌ DPU-ALDOSKI file not found!")
        dpu_processed = None
    
    # ============================================================
    # 2. Load MITS (Occupancy Data)
    # ============================================================
    mits_file = None
    for f in os.listdir(data_path):
        if 'MITS' in f and 'month' not in f and 'week' not in f:
            mits_file = f
            break
    
    if mits_file:
        mits_df = pd.read_csv(os.path.join(data_path, mits_file))
        print(f"✅ Loaded MITS: {mits_df.shape}")
        
        # Find timestamp column
        if 'Timestamp' in mits_df.columns:
            mits_df['timestamp'] = pd.to_datetime(mits_df['Timestamp'])
            print(f"   Using 'Timestamp' as timestamp column")
        else:
            print("   ⚠️ No time column found. Creating dummy timestamp.")
            mits_df['timestamp'] = pd.date_range(start='2024-01-01', periods=len(mits_df), freq='H')
        
        mits_processed = mits_df
    else:
        print("❌ MITS file not found!")
        mits_processed = None
    
    # ============================================================
    # 3. Load HKUST (Multi-Building Data) - Skip .ttl file
    # ============================================================
    print("\n⚠️ HKUST .ttl file is metadata, not data. Skipping.")
    hkust_processed = None
    
    # ============================================================
    # 4. Merge datasets
    # ============================================================
    print("\n🔄 Merging datasets...")
    
    # Start with DPU data
    if dpu_processed is not None:
        master_df = dpu_processed.copy()
        print(f"   Starting with DPU: {master_df.shape}")
    else:
        master_df = None
    
    # Merge MITS
    if mits_processed is not None and master_df is not None:
        try:
            master_df = master_df.merge(mits_processed, on='timestamp', how='left', suffixes=('', '_mits'))
            print(f"   After merging MITS: {master_df.shape}")
        except Exception as e:
            print(f"   ⚠️ Could not merge MITS: {e}")
    
    # If nothing merged, create a simple dataset
    if master_df is None or len(master_df) == 0:
        print("⚠️ No data loaded. Creating sample dataset for Digital Twin.")
        master_df = pd.DataFrame({
            'timestamp': pd.date_range(start='2024-01-01', periods=8760, freq='H'),
            'energy_kwh': np.random.uniform(50, 300, 8760),
            'temperature': np.random.uniform(15, 35, 8760),
            'occupancy': np.random.uniform(0.1, 0.9, 8760)
        })
    
    # ============================================================
    # 5. Add standard features
    # ============================================================
    if 'timestamp' in master_df.columns:
        master_df['hour'] = master_df['timestamp'].dt.hour
        master_df['day_of_week'] = master_df['timestamp'].dt.dayofweek
        master_df['month'] = master_df['timestamp'].dt.month
        master_df['is_weekend'] = master_df['day_of_week'].apply(lambda x: 1 if x >= 5 else 0)
    
    print(f"\n✅ Master dataset created: {master_df.shape[0]} rows, {master_df.shape[1]} cols")
    print(f"   Columns: {master_df.columns.tolist()[:10]}...")
    
    # Save a clean copy
    os.makedirs('data/processed', exist_ok=True)
    master_df.to_csv('data/processed/master_dataset.csv', index=False)
    print("💾 Master dataset saved to 'data/processed/master_dataset.csv'")
    
    return master_df

if __name__ == "__main__":
    df = load_and_merge_data()
    print("\n📊 Preview of master dataset:")
    print(df.head())
    print(f"\n📊 Dataset Info:")
    print(df.info())