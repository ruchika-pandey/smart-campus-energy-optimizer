# models/explain_shap.py
import torch
import numpy as np
import shap
import matplotlib.pyplot as plt
import os
from models.multi_horizon_dataloader import get_dataloaders
from models.multi_horizon_lstm import MultiHorizonLSTM

def explain():
    print("Loading data and model for SHAP explanation...")
    
    # 1. Load a small batch of background data for SHAP
    data_path = "data/processed/master_dataset.csv"
    _, test_loader, scaler = get_dataloaders(data_path, batch_size=1)
    
    background_data = []
    test_data = []
    for i, (x, y) in enumerate(test_loader):
        if i < 10:
            background_data.append(x[0].numpy().flatten()) # Flatten (24, 1) to (24,)
        elif i < 15:
            test_data.append(x[0].numpy().flatten())       # Flatten (24, 1) to (24,)
        else:
            break
            
    background_data = np.array(background_data)  # Shape: (10, 24)
    test_data = np.array(test_data)              # Shape: (5, 24)

    # 2. Load the model
    model = MultiHorizonLSTM(input_size=1, hidden_size=64, num_layers=2, output_size=4)
    model.load_state_dict(torch.load("models/saved/multi_horizon_lstm.pth"))
    model.eval()

    # 3. Prediction wrapper for SHAP
    # SHAP passes 2D data (samples, 24). We need to reshape it to 3D (samples, 24, 1) for the LSTM.
    def predict_next_hour(x_2d):
        x_3d = x_2d.reshape(x_2d.shape[0], 24, 1)
        with torch.no_grad():
            tensor_x = torch.tensor(x_3d, dtype=torch.float32)
            preds = model(tensor_x)
            return preds[:, 0].numpy()  # Return only the 1-hour horizon prediction

    # 4. Run SHAP KernelExplainer
    print("Running SHAP KernelExplainer (this may take a minute)...")
    explainer = shap.KernelExplainer(predict_next_hour, background_data)
    
    # nsamples=100 speeds it up significantly
    shap_values = explainer.shap_values(test_data, nsamples=100) 

    # 5. Save the SHAP Summary Plot
    os.makedirs("reports", exist_ok=True)
    plt.figure(figsize=(10, 6))
    
    # Calculate mean absolute SHAP value for each of the 24 past hours
    mean_shap = np.mean(np.abs(shap_values), axis=0)
    
    plt.bar(range(1, 25), mean_shap, color='teal')
    plt.title("SHAP Feature Importance: Impact of Past 24 Hours on Next-Hour Prediction")
    plt.xlabel("Hour in the Past (24 = most recent)")
    plt.ylabel("Mean |SHAP Value| (Impact on Prediction)")
    plt.xticks(range(1, 25, 2))
    plt.grid(axis='y', alpha=0.3)
    
    plt.savefig("reports/shap_importance.png")
    print("SHAP plot saved to reports/shap_importance.png")

if __name__ == "__main__":
    explain()