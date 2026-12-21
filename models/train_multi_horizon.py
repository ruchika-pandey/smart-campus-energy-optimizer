# models/train_multi_horizon.py
import torch
import torch.nn as nn
import torch.optim as optim
import os
from models.multi_horizon_dataloader import get_dataloaders
from models.multi_horizon_lstm import MultiHorizonLSTM

def train_model():
    # 1. Load Data
    data_path = "data/processed/master_dataset.csv" 
    train_loader, test_loader, scaler = get_dataloaders(data_path, batch_size=32)
    print(f"Data loaded. Batches: Train={len(train_loader)}, Test={len(test_loader)}")

    # 2. Initialize Model
    model = MultiHorizonLSTM(input_size=1, hidden_size=64, num_layers=2, output_size=4)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0001)  # Lowered from 0.001 to prevent nan

    # 3. Training Loop
    epochs = 15
    print("Starting Multi-Horizon Training...")
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            
            # Forward pass
            predictions = model(batch_x)
            loss = criterion(predictions, batch_y)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.6f}")

    # 4. Save the Model
    os.makedirs("models/saved", exist_ok=True)
    torch.save(model.state_dict(), "models/saved/multi_horizon_lstm.pth")
    print("Success! Model saved to models/saved/multi_horizon_lstm.pth")

if __name__ == "__main__":
    train_model()