# digital_twin/test_simulation.py
from building_sim import BuildingSimulation
import pandas as pd

def rule_based_policy(hour, temperature, occupancy):
    """Simple policy: Turn AC ON if occupancy > 30% and temperature > 24°C"""
    if occupancy > 0.3 and temperature > 24:
        return 1  # AC ON
    elif occupancy > 0.1 and temperature > 26:
        return 2  # Pre-cool
    else:
        return 0  # OFF

# Create the Digital Twin
building = BuildingSimulation("Library")

# Simulate a day
results = building.simulate_day(rule_based_policy)

# Print summary
print("🏢 BUILDING SIMULATION RESULTS")
print("=" * 50)
print(f"Total Energy: {results['energy_consumption'].sum():.1f} kWh")
print(f"Total Cost: ₹{results['cost'].sum():.2f}")
print(f"Average Temperature: {results['temperature'].mean():.1f}°C")
print(f"Peak Energy: {results['energy_consumption'].max():.1f} kWh")

# Show hourly breakdown
print("\n📊 HOURLY BREAKDOWN")
print("-" * 70)
print(f"{'Hour':<6} {'Energy':<10} {'Cost':<10} {'Temp':<8} {'Occupancy':<10} {'Status':<10}")
print("-" * 70)
for _, row in results.iterrows():
    print(f"{int(row['hour']):02d}:00   {row['energy_consumption']:<10.1f} ₹{row['cost']:<9.2f} {row['temperature']:<8.1f} {row['occupancy']:<10.2f} {row['ac_status']:<10}")