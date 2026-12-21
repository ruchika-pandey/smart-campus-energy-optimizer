# models/multi_horizon_lstm.py
import torch
import torch.nn as nn

class MultiHorizonLSTM(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, output_size=4):
        super(MultiHorizonLSTM, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # LSTM Layer
        self.lstm = nn.LSTM(
            input_size=input_size, 
            hidden_size=hidden_size, 
            num_layers=num_layers, 
            batch_first=True
        )
        
        # Fully connected layer to map to our 4 horizons
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # Forward propagate LSTM
        out, _ = self.lstm(x) 
        
        # We only need the output of the last time step (the most recent memory)
        last_time_step = out[:, -1, :] 
        
        # Pass through linear layer to get 4 outputs
        predictions = self.fc(last_time_step)
        return predictions