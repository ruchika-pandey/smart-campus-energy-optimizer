# models/multi_horizon_dataloader.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import torch
from torch.utils.data import Dataset, DataLoader
import os

class EnergyDataset(Dataset):
    def __init__(self, data_path, seq_length=24, horizons=[1, 24, 168, 720]):
        """
        seq_length: How many hours of past data to look at (e.g., 24 hours).
        horizons: Number of hours into the future to predict. 
                  1=next hour, 24=next day, 168=next week, 720=next month.
        """
        self.seq_length = seq_length
        self.horizons = horizons
        self.target_col = 'energy'
        
        # Load data
        if not os.path.exists(data_path):
            print(f"WARNING: {data_path} not found. Generating dummy data for testing...")
            os.makedirs("data/processed", exist_ok=True)
            dummy_df = pd.DataFrame({"energy": np.random.rand(2000) * 100})
            dummy_df.to_csv(data_path, index=False)
            
        df = pd.read_csv(data_path)
        
        # 1. Clean the data: remove NaN and infinities
        df = df.dropna()
        df = df.replace([np.inf, -np.inf], np.nan).dropna()
        
        # 2. Make sure we have enough data
        if len(df) < 1500:
            print("Dataset too small after cleaning. Padding with synthetic data...")
            pad_size = 1500 - len(df)
            pad_df = pd.DataFrame({self.target_col: np.random.rand(pad_size) * 100})
            df = pd.concat([df, pad_df], ignore_index=True)
        
        # Check for target column
        if 'energy' not in df.columns:
            if 'energy_consumed' in df.columns:
                self.target_col = 'energy_consumed'
            elif 'Total Energy' in df.columns:
                self.target_col = 'Total Energy'
            else:
                # If no energy column exists, use the first numeric column
                self.target_col = df.select_dtypes(include=[np.number]).columns[0]
        
        # Normalize data
        self.scaler = MinMaxScaler()
        self.scaled_data = self.scaler.fit_transform(df[[self.target_col]].values)
        
        self.x, self.y = self._create_sequences()

    def _create_sequences(self):
        x, y = [], []
        max_horizon = max(self.horizons)
        
        # Loop through data to create sequences
        for i in range(len(self.scaled_data) - self.seq_length - max_horizon):
            # Input: Past 'seq_length' hours
            past_sequence = self.scaled_data[i : i + self.seq_length]
            
            # Output: Energy at specific future horizons
            future_targets = [self.scaled_data[i + self.seq_length + h - 1][0] for h in self.horizons]
            
            x.append(past_sequence)
            y.append(future_targets)
            
        return np.array(x), np.array(y)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return torch.tensor(self.x[idx], dtype=torch.float32), torch.tensor(self.y[idx], dtype=torch.float32)

def get_dataloaders(data_path, batch_size=32):
    dataset = EnergyDataset(data_path)
    
    # Split into train and test sets (80% / 20%)
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_dataset, test_dataset = torch.utils.data.random_split(dataset, [train_size, test_size])
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, test_loader, dataset.scaler