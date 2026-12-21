# models/what_if_sim.py
import torch
import numpy as np
from models.multi_horizon_dataloader import get_dataloaders
from models.multi_horizon_lstm import MultiHorizonLSTM
import matplotlib.pyplot as plt
import os

def what_if_simulation():
    print("--- Running What-If Simulation ---")
    
    # Load model and data
    data_path = "data/processed/master_dataset.csv"
    _, test_loader, scaler = get_dataloaders(data_path, batch_size=1)
    
    model = MultiHorizonLSTM(input_size=1, hidden_size=64, num_layers=2, output_size=4)
    model.load_state_dict(torch.load("models/saved/multi_horizon_lstm.pth"))
    model.eval()

    # Get one sample of recent history (past 24 hours)
    inputs, _ = next(iter(test_loader))
    past_energy = scaler.inverse_transform(inputs[0].numpy())
    
    # Define scenarios
    scenarios = {
        "Baseline (Actual Data)": 1.0,     # No change
        "Setpoint +2°C (Energy Efficiency)": 0.8,  # 20% energy reduction
        "Setpoint -2°C (More Cooling)": 1.25      # 25% energy increase
    }
    
    plt.figure(figsize=(12, 6))
    plt.plot(range(24), past_energy, label="Past 24 Hours", color="blue", linewidth=2)
    
    colors = ["gray", "green", "red"]
    
    for i, (name, multiplier) in enumerate(scenarios.items()):
        # Apply the "What-If" multiplier to the input data
        modified_input = inputs * multiplier
        
        with torch.no_grad():
            preds = model(modified_input)
            
        preds_inv = scaler.inverse_transform(preds.numpy().reshape(-1, 1)).flatten()
        
        # Plot the 4 horizons
        future_x = [24 + [1, 24, 168, 720][j] for j in range(4)]
        plt.scatter(future_x, preds_inv, label=name, color=colors[i], marker="o", s=100)
        
        print(f"\nScenario: {name}")
        print(f"  Next Hour Prediction: {preds_inv[0]:.2f} kWh")
        print(f"  Next Day Prediction:  {preds_inv[1]:.2f} kWh")
        print(f"  Next Week Prediction: {preds_inv[2]:.2f} kWh")
        print(f"  Next Month Prediction:{preds_inv[3]:.2f} kWh")

    plt.title("What-If Simulator: Energy Forecast Scenarios")
    plt.xlabel("Time Steps (Hours)")
    plt.ylabel("Energy (kWh)")
    plt.legend()
    os.makedirs("reports", exist_ok=True)
    plt.savefig("reports/what_if_scenarios.png")
    print("\nWhat-If plot saved to reports/what_if_scenarios.png")

if __name__ == "__main__":
    what_if_simulation()