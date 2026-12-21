# notebooks/explore_data.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from datetime import datetime

# Set style
plt.style.use('dark_background')
sns.set_palette("husl")

print("="*60)
print("📊 SMART CAMPUS ENERGY DATA EXPLORATION")
print("="*60)

# ============================================================
# 1. LOAD THE MASTER DATASET
# ============================================================
print("\n1️⃣ LOADING MASTER DATASET...")
try:
    df = pd.read_csv('data/processed/master_dataset.csv')
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    print(f"✅ Loaded {len(df):,} records from master_dataset.csv")
    print(f"   Columns: {df.columns.tolist()}")
    print(f"   Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
except FileNotFoundError:
    print("❌ master_dataset.csv not found. Run data_loader.py first!")
    exit()

# ============================================================
# 2. BASIC STATISTICS
# ============================================================
print("\n2️⃣ BASIC STATISTICS")
print("-"*40)

print("\n📊 Numeric Columns Summary:")
numeric_cols = df.select_dtypes(include=[np.number]).columns
print(df[numeric_cols].describe())

print("\n📊 Missing Values:")
print(df.isnull().sum())

print("\n📊 Data Types:")
print(df.dtypes)

# ============================================================
# 3. ENERGY CONSUMPTION PATTERNS
# ============================================================
print("\n3️⃣ ENERGY CONSUMPTION PATTERNS")
print("-"*40)

# Find energy column
energy_cols = [col for col in df.columns if 'power' in col.lower() or 'energy' in col.lower()]
if energy_cols:
    energy_col = energy_cols[0]
    print(f"✅ Using '{energy_col}' as energy column")
else:
    print("❌ No energy column found. Using 'Power' if available.")
    energy_col = 'Power' if 'Power' in df.columns else None

if energy_col and energy_col in df.columns:
    # Hourly pattern
    hourly_pattern = df.groupby('hour')[energy_col].mean()
    print(f"\n📈 Average Energy by Hour:")
    print(hourly_pattern)
    
    # Peak hour
    peak_hour = hourly_pattern.idxmax()
    peak_value = hourly_pattern.max()
    print(f"\n⚡ Peak Hour: {peak_hour}:00 with {peak_value:.2f} {energy_col}")
    
    # Daily pattern
    if 'day_of_week' in df.columns:
        daily_pattern = df.groupby('day_of_week')[energy_col].mean()
        days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        print(f"\n📅 Average Energy by Day:")
        for i, val in enumerate(daily_pattern):
            print(f"   {days[i]}: {val:.2f} {energy_col}")

# ============================================================
# 4. TEMPERATURE VS ENERGY
# ============================================================
print("\n4️⃣ TEMPERATURE VS ENERGY CORRELATION")
print("-"*40)

temp_cols = [col for col in df.columns if 'temp' in col.lower()]
if temp_cols and energy_col and energy_col in df.columns:
    temp_col = temp_cols[0]
    correlation = df[temp_col].corr(df[energy_col])
    print(f"✅ Correlation between {temp_col} and {energy_col}: {correlation:.3f}")
    if correlation > 0.5:
        print("   🔥 Strong positive correlation: Higher temperature = More energy")
    elif correlation < -0.5:
        print("   ❄️ Strong negative correlation: Higher temperature = Less energy")
    else:
        print("   🌤️ Moderate or weak correlation")

# ============================================================
# 5. OCCUPANCY VS ENERGY
# ============================================================
print("\n5️⃣ OCCUPANCY VS ENERGY")
print("-"*40)

occupancy_cols = [col for col in df.columns if 'occupancy' in col.lower() or 'occ' in col.lower()]
if occupancy_cols and energy_col and energy_col in df.columns:
    occ_col = occupancy_cols[0]
    correlation = df[occ_col].corr(df[energy_col])
    print(f"✅ Correlation between {occ_col} and {energy_col}: {correlation:.3f}")
    
    # Group by occupancy bins
    df['occ_bin'] = pd.cut(df[occ_col], bins=[0, 0.3, 0.6, 1.0], labels=['Low', 'Medium', 'High'])
    occ_energy = df.groupby('occ_bin')[energy_col].mean()
    print(f"\n📊 Energy by Occupancy Level:")
    for level, val in occ_energy.items():
        print(f"   {level}: {val:.2f} {energy_col}")

# ============================================================
# 6. GENERATE VISUALIZATIONS
# ============================================================
print("\n6️⃣ GENERATING VISUALIZATIONS")
print("-"*40)

os.makedirs('visualizations', exist_ok=True)

# Create a figure with subplots
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Smart Campus Energy Data Exploration', fontsize=16, color='white')

# Plot 1: Hourly Energy Pattern
if energy_col and energy_col in df.columns:
    hourly_pattern.plot(kind='bar', ax=axes[0,0], color='#e41e26')
    axes[0,0].set_title('Average Hourly Energy Consumption', color='white')
    axes[0,0].set_xlabel('Hour of Day')
    axes[0,0].set_ylabel(f'Energy ({energy_col})')
    axes[0,0].grid(True, alpha=0.3)

# Plot 2: Temperature vs Energy
if temp_cols and energy_col and energy_col in df.columns:
    temp_col = temp_cols[0]
    axes[0,1].scatter(df[temp_col].sample(1000), df[energy_col].sample(1000), alpha=0.3, color='#4f9cf7')
    axes[0,1].set_title(f'{temp_col} vs {energy_col}', color='white')
    axes[0,1].set_xlabel(temp_col)
    axes[0,1].set_ylabel(f'Energy ({energy_col})')
    axes[0,1].grid(True, alpha=0.3)

# Plot 3: Occupancy vs Energy
if occupancy_cols and energy_col and energy_col in df.columns:
    occ_col = occupancy_cols[0]
    axes[1,0].scatter(df[occ_col].sample(1000), df[energy_col].sample(1000), alpha=0.3, color='#2ecc71')
    axes[1,0].set_title(f'{occ_col} vs {energy_col}', color='white')
    axes[1,0].set_xlabel(occ_col)
    axes[1,0].set_ylabel(f'Energy ({energy_col})')
    axes[1,0].grid(True, alpha=0.3)

# Plot 4: Energy Distribution
if energy_col and energy_col in df.columns:
    axes[1,1].hist(df[energy_col].dropna(), bins=50, color='#f1c40f', alpha=0.7)
    axes[1,1].set_title(f'Distribution of {energy_col}', color='white')
    axes[1,1].set_xlabel(f'Energy ({energy_col})')
    axes[1,1].set_ylabel('Frequency')
    axes[1,1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('visualizations/data_exploration.png', dpi=300, facecolor='#0a0a0a')
print("✅ Visualization saved to 'visualizations/data_exploration.png'")

# ============================================================
# 7. SUMMARY
# ============================================================
print("\n" + "="*60)
print("📋 DATA EXPLORATION SUMMARY")
print("="*60)

print(f"""
✅ Total Records: {len(df):,}
✅ Date Range: {df['timestamp'].min()} to {df['timestamp'].max()}
✅ Numerical Features: {len(numeric_cols)}
✅ Energy Column: {energy_col}

Key Insights:
1. Peak Energy Usage: {peak_hour}:00 ({peak_value:.2f} {energy_col})
2. Temperature-Energy Correlation: {correlation:.3f if temp_cols and energy_col else 'N/A'}
3. Occupancy-Energy Correlation: {correlation:.3f if occupancy_cols and energy_col else 'N/A'}
""")

print("\n🚀 Next Step: Use this understanding to build your Digital Twin simulation.")
print("💡 Run: streamlit run dashboard/app.py to see visualizations.")

plt.show()