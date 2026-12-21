# models/evaluate_multi_horizon.py
import torch
import matplotlib.pyplot as plt
import numpy as np
from models.multi_horizon_dataloader import get_dataloaders
from models.multi_horizon_lstm import MultiHorizonLSTM
import os

def evaluate():
    # Load data and model
    data_path = "data/processed/master_dataset.csv"
    _, test_loader, scaler = get_dataloaders(data_path, batch_size=1)
    
    model = MultiHorizonLSTM(input_size=1, hidden_size=64, num_layers=2, output_size=4)
    model.load_state_dict(torch.load("models/saved/multi_horizon_lstm.pth"))
    model.eval()

    # Get one batch of test data
    inputs, actuals = next(iter(test_loader))
    
    with torch.no_grad():
        predictions = model(inputs)
        
    # Inverse transform to get real energy values back
    inputs_inv = scaler.inverse_transform(inputs[0].numpy())
    actuals_inv = scaler.inverse_transform(actuals.numpy().reshape(-1, 1)).flatten()
    preds_inv = scaler.inverse_transform(predictions.numpy().reshape(-1, 1)).flatten()

    # Print Results in terminal
    horizons = ["Next Hour", "Next Day", "Next Week", "Next Month"]
    print("\n--- Multi-Horizon Predictions ---")
    for i, h in enumerate(horizons):
        print(f"{h:12}: Actual = {actuals_inv[i]:.2f} kWh | Predicted = {preds_inv[i]:.2f} kWh")

    # Create a plot
    plt.figure(figsize=(10, 6))
    
    # Plot historical data
    history_x = np.arange(len(inputs_inv))
    plt.plot(history_x, inputs_inv, label="Past Energy (Input)", color="blue")
    
    # Plot future horizons
    future_x = [len(inputs_inv) + [1, 24, 168, 720][i] for i in range(4)]
    plt.scatter(future_x, actuals_inv, color="green", label="Actual Future", zorder=5)
    plt.scatter(future_x, preds_inv, color="red", marker="x", s=100, label="Predicted Future", zorder=5)
    
    # Formatting
    plt.title("Multi-Horizon Forecasting (1h, 1d, 1w, 1m)")
    plt.xlabel("Time Steps (Hours)")
    plt.ylabel("Energy (kWh)")
    plt.legend()
    
    # Save plot
    os.makedirs("reports", exist_ok=True)
    plt.savefig("reports/multi_horizon_forecast.png")
    print("\nPlot saved to reports/multi_horizon_forecast.png")

if __name__ == "__main__":
    evaluate()