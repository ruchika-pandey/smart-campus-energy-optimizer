# check_datasets.py
import pandas as pd
import os

DATA_PATH = 'data/raw/'

# List all files in raw folder
print("📁 Files in data/raw/:")
for file in os.listdir(DATA_PATH):
    if file.endswith('.csv') or file.endswith('.xlsx'):
        print(f"  - {file}")

print("\n" + "="*60)

# Check DPU-ALDOSKI
try:
    dpu_file = None
    for f in os.listdir(DATA_PATH):
        if 'DPU' in f or 'ALDOSKI' in f:
            dpu_file = f
            break
    
    if dpu_file:
        print(f"\n📊 DPU-ALDOSKI file: {dpu_file}")
        df = pd.read_csv(os.path.join(DATA_PATH, dpu_file))
        print(f"   Shape: {df.shape}")
        print(f"   Columns: {df.columns.tolist()}")
        print(f"   First 2 rows:\n{df.head(2)}")
    else:
        print("\n❌ DPU-ALDOSKI file not found!")
        
except Exception as e:
    print(f"❌ Error reading DPU-ALDOSKI: {e}")

print("\n" + "="*60)

# Check MITS
try:
    mits_file = None
    for f in os.listdir(DATA_PATH):
        if 'MITS' in f:
            mits_file = f
            break
    
    if mits_file:
        print(f"\n📊 MITS file: {mits_file}")
        df = pd.read_csv(os.path.join(DATA_PATH, mits_file))
        print(f"   Shape: {df.shape}")
        print(f"   Columns: {df.columns.tolist()}")
        print(f"   First 2 rows:\n{df.head(2)}")
    else:
        print("\n❌ MITS file not found!")
        
except Exception as e:
    print(f"❌ Error reading MITS: {e}")

print("\n" + "="*60)

# Check HKUST
try:
    hkust_files = [f for f in os.listdir(DATA_PATH) if 'HKUST' in f]
    if hkust_files:
        print(f"\n📊 HKUST files: {hkust_files}")
        if hkust_files[0].endswith('.xlsx'):
            df = pd.read_excel(os.path.join(DATA_PATH, hkust_files[0]))
        else:
            df = pd.read_csv(os.path.join(DATA_PATH, hkust_files[0]))
        print(f"   Shape: {df.shape}")
        print(f"   Columns: {df.columns.tolist()}")
        print(f"   First 2 rows:\n{df.head(2)}")
    else:
        print("\n❌ HKUST file not found!")
        
except Exception as e:
    print(f"❌ Error reading HKUST: {e}")