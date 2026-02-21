import torch
import torch.nn as nn

class CNNLSTMNet(nn.Module):
    def __init__(self, n_features, n_classes, hidden_dim=64, num_layers=1):
        super(CNNLSTMNet, self).__init__()

        # CNN for feature extraction
        self.conv1 = nn.Conv1d(in_channels=n_features, out_channels=32, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(kernel_size=2)

        # LSTM for temporal patterns
        self.lstm = nn.LSTM(input_size=32, hidden_size=hidden_dim, num_layers=num_layers, batch_first=True)

        # Fully connected output layer
        self.fc = nn.Linear(hidden_dim, n_classes)

    def forward(self, x):
        # x shape: (batch, seq_len, n_features)
        x = x.permute(0, 2, 1)   # → (batch, n_features, seq_len)
        x = self.conv1(x)        # → (batch, 32, seq_len)
        x = self.relu(x)
        x = self.pool(x)         # → (batch, 32, seq_len/2)

        x = x.permute(0, 2, 1)   # → (batch, seq_len/2, 32)
        _, (hn, _) = self.lstm(x)  # hn → (num_layers, batch, hidden_dim)

        out = self.fc(hn[-1])    # Take last layer's hidden state
        return out
