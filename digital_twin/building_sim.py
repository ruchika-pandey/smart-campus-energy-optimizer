# digital_twin/building_sim.py
import pandas as pd
import numpy as np
import os

class BuildingSimulation:
    def __init__(self, building_name="Building_A", data_path="data/processed/master_dataset.csv"):
        self.building_name = building_name
        self.current_time = 0
        
        # Try to load real data
        try:
            self.data = pd.read_csv(data_path)
            self.data['timestamp'] = pd.to_datetime(self.data['timestamp'])
            print(f"✅ Loaded real data from {data_path}")
            print(f"   Records: {len(self.data)}, Columns: {len(self.data.columns)}")
        except Exception as e:
            print(f"⚠️ Real data not found ({e}). Using generated sample data.")
            self.generate_sample_data()
        
        # Set initial conditions
        self.current_temperature = 22.0
        self.outside_temperature = 28.0
        self.occupancy = 0.5
        self.setpoint = 24.0
        self.ac_status = "OFF"
        self.energy_consumption = 0.0
        self.cost = 0.0
        
        # Tariff
        self.tariff = {
            'peak': {'hours': [14, 15, 16, 17], 'rate': 10.0},
            'off_peak': {'rate': 4.0}
        }
    
    def generate_sample_data(self):
        """Generate sample data if real data not available."""
        np.random.seed(42)
        dates = pd.date_range('2025-01-01', periods=8760, freq='h')
        
        self.data = pd.DataFrame({
            'timestamp': dates,
            'hour': dates.hour,
            'day_of_week': dates.dayofweek,
            'month': dates.month,
            'Power': 100 + 20 * np.sin(2 * np.pi * (dates.hour - 6) / 24) + np.random.normal(0, 10, 8760),
            'Temperature': 20 + 10 * np.sin(2 * np.pi * (dates.dayofyear - 105) / 365) + np.random.normal(0, 3, 8760),
            'Humidity': 50 + 20 * np.sin(2 * np.pi * (dates.hour - 12) / 24) + np.random.normal(0, 5, 8760),
            'Occupancy': 0.3 + 0.5 * np.sin(2 * np.pi * (dates.hour - 8) / 16) + np.random.normal(0, 0.05, 8760)
        })
        self.data['Power'] = np.maximum(20, self.data['Power'])
        self.data['Occupancy'] = np.clip(self.data['Occupancy'], 0.05, 0.95)
        print("✅ Generated sample data: 8760 records")
    
    def get_energy_for_hour(self, hour):
        """Get energy from dataset for a specific hour."""
        if self.data is None or len(self.data) == 0:
            return 100.0
        
        # Filter by hour
        hour_data = self.data[self.data['hour'] == hour]
        if len(hour_data) == 0:
            # If no data for this hour, return average
            if 'Power' in self.data.columns:
                return self.data['Power'].mean()
            elif 'energy_kwh' in self.data.columns:
                return self.data['energy_kwh'].mean()
            return 100.0
        
        # Find energy/power column
        for col in ['Power', 'power_kwh', 'energy_kwh', 'L_1', 'L_4']:
            if col in hour_data.columns:
                value = hour_data[col].mean()
                if not pd.isna(value):
                    return value
        
        return 100.0  # fallback
    
    def get_temperature_for_hour(self, hour):
        """Get temperature from dataset for a specific hour."""
        if self.data is None or len(self.data) == 0:
            return 25.0
        
        hour_data = self.data[self.data['hour'] == hour]
        if len(hour_data) == 0:
            if 'Temperature' in self.data.columns:
                return self.data['Temperature'].mean()
            return 25.0
        
        for col in ['Temperature', 'Temp_C', 'temperature']:
            if col in hour_data.columns:
                value = hour_data[col].mean()
                if not pd.isna(value):
                    return value
        
        return 25.0  # fallback
    
    def get_occupancy_for_hour(self, hour):
        """Get occupancy from dataset for a specific hour."""
        if self.data is None or len(self.data) == 0:
            return 0.5
        
        hour_data = self.data[self.data['hour'] == hour]
        if len(hour_data) == 0:
            if 'Occupancy' in self.data.columns:
                return self.data['Occupancy'].mean()
            return 0.5
        
        for col in ['Occupancy', 'occupancy']:
            if col in hour_data.columns:
                value = hour_data[col].mean()
                if not pd.isna(value):
                    return value
        
        return 0.5  # fallback
    
    def step(self, action):
        """Simulate one hour. action: 0=OFF, 1=ON, 2=PRECOOL"""
        self.current_time += 1
        hour = self.current_time % 24
        
        base_energy = self.get_energy_for_hour(hour)
        base_temp = self.get_temperature_for_hour(hour)
        self.occupancy = self.get_occupancy_for_hour(hour)
        
        # Update outside temperature
        self.outside_temperature = base_temp
        
        # Action logic
        if action == 1:  # AC ON
            self.ac_status = "ON"
            if self.current_temperature > self.setpoint:
                self.current_temperature -= 0.5
            else:
                self.current_temperature += 0.1
            self.hvac_energy = base_energy * 0.6
        elif action == 2:  # PRECOOL
            self.ac_status = "PRECOOL"
            self.current_temperature -= 0.3
            self.hvac_energy = base_energy * 0.4
        else:  # OFF
            self.ac_status = "OFF"
            if self.current_temperature < self.outside_temperature:
                self.current_temperature += 0.1
            self.hvac_energy = 5.0
        
        # Lighting energy based on hour
        if 8 <= hour <= 18:
            lighting_factor = 0.7
        else:
            lighting_factor = 0.2
        
        # Total energy
        self.energy_consumption = self.hvac_energy + 30 * self.occupancy * lighting_factor
        self.cost = self.get_electricity_cost(hour, self.energy_consumption)
        
        return {
            'energy_consumption': round(self.energy_consumption, 2),
            'cost': round(self.cost, 2),
            'temperature': round(self.current_temperature, 1),
            'occupancy': round(self.occupancy, 2),
            'hvac_energy': round(self.hvac_energy, 2),
            'ac_status': self.ac_status,
            'hour': hour,
            'is_peak': hour in self.tariff['peak']['hours']
        }
    
    def simulate_day(self, policy):
        """Simulate a full day using a given policy function."""
        self.reset()
        results = []
        for _ in range(24):
            hour = self.current_time % 24
            action = policy(hour, self.current_temperature, self.occupancy)
            results.append(self.step(action))
        return pd.DataFrame(results)
    
    def reset(self):
        """Reset the simulation."""
        self.current_time = 0
        self.current_temperature = 22.0
        self.energy_consumption = 0.0
        self.cost = 0.0
        return self.step(0)
    
    def get_electricity_cost(self, hour, energy_kwh):
        """Calculate cost based on time-of-use tariff."""
        if hour in self.tariff['peak']['hours']:
            return energy_kwh * self.tariff['peak']['rate']
        return energy_kwh * self.tariff['off_peak']['rate']