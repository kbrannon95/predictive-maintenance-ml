"""LSTM model for RUL prediction using temporal sequences."""

import numpy as np
import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
import joblib


class RULDataset(Dataset):
    """PyTorch dataset for RUL sequence data."""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class LSTMNetwork(nn.Module):
    """LSTM network for RUL regression."""

    def __init__(self, input_dim: int, hidden_dim: int = 64, n_layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_dim, 32)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(32, 1)

    def forward(self, x):
        # x shape: (batch, seq_len, features)
        lstm_out, _ = self.lstm(x)
        # Take the last time step output
        last_output = lstm_out[:, -1, :]
        x = self.dropout(last_output)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x.squeeze(-1)


class LSTMModel:
    """LSTM model wrapper for RUL prediction.
    
    Handles sequence creation, training, and prediction.
    """

    def __init__(
        self,
        seq_length: int = 30,
        hidden_dim: int = 64,
        n_layers: int = 2,
        dropout: float = 0.3,
        lr: float = 0.001,
        batch_size: int = 256,
        epochs: int = 50,
        patience: int = 10,
        device: str = None,
    ):
        self.seq_length = seq_length
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.dropout = dropout
        self.lr = lr
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.scaler = StandardScaler()
        self.network = None
        self.is_fitted = False
        self.train_losses = []
        self.val_losses = []

    def _create_sequences(
        self, df_scaled: np.ndarray, engine_ids: np.ndarray, rul: np.ndarray = None
    ) -> tuple:
        """Create fixed-length sequences from time series data.
        
        Groups data by engine_id and creates sliding windows.
        """
        X_seq, y_seq = [], []
        unique_engines = np.unique(engine_ids)

        for eid in unique_engines:
            mask = engine_ids == eid
            engine_data = df_scaled[mask]
            engine_rul = rul[mask] if rul is not None else None

            n_cycles = len(engine_data)

            if n_cycles < self.seq_length:
                # Pad with zeros at the beginning
                pad_length = self.seq_length - n_cycles
                padded = np.vstack([
                    np.zeros((pad_length, engine_data.shape[1])),
                    engine_data,
                ])
                X_seq.append(padded)
                if engine_rul is not None:
                    y_seq.append(engine_rul[-1])
            else:
                # Sliding window
                for i in range(n_cycles - self.seq_length + 1):
                    X_seq.append(engine_data[i:i + self.seq_length])
                    if engine_rul is not None:
                        y_seq.append(engine_rul[i + self.seq_length - 1])

        X_seq = np.array(X_seq)
        y_seq = np.array(y_seq) if rul is not None else None

        return X_seq, y_seq

    def _create_test_sequences(
        self, df_scaled: np.ndarray, engine_ids: np.ndarray
    ) -> np.ndarray:
        """Create sequences from test data — one per engine using last cycles."""
        X_seq = []
        unique_engines = np.unique(engine_ids)

        for eid in unique_engines:
            mask = engine_ids == eid
            engine_data = df_scaled[mask]
            n_cycles = len(engine_data)

            if n_cycles >= self.seq_length:
                X_seq.append(engine_data[-self.seq_length:])
            else:
                pad_length = self.seq_length - n_cycles
                padded = np.vstack([
                    np.zeros((pad_length, engine_data.shape[1])),
                    engine_data,
                ])
                X_seq.append(padded)

        return np.array(X_seq)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        engine_ids: np.ndarray,
        val_split: float = 0.15,
    ) -> "LSTMModel":
        """Train the LSTM model.
        
        Args:
            X: Feature matrix (n_samples, n_features)
            y: Target RUL values
            engine_ids: Engine IDs for sequence grouping
            val_split: Fraction of engines for validation
        """
        # Scale features
        X_scaled = self.scaler.fit_transform(X)

        # Split by engine for validation
        unique_engines = np.unique(engine_ids)
        np.random.seed(42)
        np.random.shuffle(unique_engines)
        n_val = max(1, int(len(unique_engines) * val_split))
        val_engines = set(unique_engines[:n_val])
        train_engines = set(unique_engines[n_val:])

        train_mask = np.isin(engine_ids, list(train_engines))
        val_mask = np.isin(engine_ids, list(val_engines))

        # Create sequences
        X_train_seq, y_train_seq = self._create_sequences(
            X_scaled[train_mask], engine_ids[train_mask], y[train_mask]
        )
        X_val_seq, y_val_seq = self._create_sequences(
            X_scaled[val_mask], engine_ids[val_mask], y[val_mask]
        )

        # Create data loaders
        train_dataset = RULDataset(X_train_seq, y_train_seq)
        val_dataset = RULDataset(X_val_seq, y_val_seq)

        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=self.batch_size)

        # Initialize network
        input_dim = X_scaled.shape[1]
        self.network = LSTMNetwork(
            input_dim=input_dim,
            hidden_dim=self.hidden_dim,
            n_layers=self.n_layers,
            dropout=self.dropout,
        ).to(self.device)

        optimizer = torch.optim.Adam(self.network.parameters(), lr=self.lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=5, factor=0.5
        )
        criterion = nn.MSELoss()

        # Training loop
        best_val_loss = float("inf")
        patience_counter = 0
        best_state = None

        for epoch in range(self.epochs):
            # Train
            self.network.train()
            train_loss = 0
            for X_batch, y_batch in train_loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)

                optimizer.zero_grad()
                pred = self.network(X_batch)
                loss = criterion(pred, y_batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), 1.0)
                optimizer.step()
                train_loss += loss.item() * len(X_batch)

            train_loss /= len(train_dataset)
            self.train_losses.append(train_loss)

            # Validate
            self.network.eval()
            val_loss = 0
            with torch.no_grad():
                for X_batch, y_batch in val_loader:
                    X_batch = X_batch.to(self.device)
                    y_batch = y_batch.to(self.device)
                    pred = self.network(X_batch)
                    loss = criterion(pred, y_batch)
                    val_loss += loss.item() * len(X_batch)

            val_loss /= len(val_dataset)
            self.val_losses.append(val_loss)
            scheduler.step(val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.cpu().clone() for k, v in self.network.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1

            if (epoch + 1) % 5 == 0:
                print(f"  Epoch {epoch + 1}/{self.epochs} — Train Loss: {train_loss:.4f} — Val Loss: {val_loss:.4f}")

            if patience_counter >= self.patience:
                print(f"  Early stopping at epoch {epoch + 1}")
                break

        # Load best model
        if best_state:
            self.network.load_state_dict(best_state)
        self.network.to(self.device)
        self.is_fitted = True

        return self

    def predict(self, X: np.ndarray, engine_ids: np.ndarray) -> np.ndarray:
        """Predict RUL for test engines (one prediction per engine)."""
        X_scaled = self.scaler.transform(X)
        X_seq = self._create_test_sequences(X_scaled, engine_ids)

        self.network.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X_seq).to(self.device)
            predictions = self.network(X_tensor).cpu().numpy()

        return np.clip(predictions, 0, None)

    def save(self, path: str):
        save_dict = {
            "network_state": self.network.state_dict() if self.network else None,
            "scaler": self.scaler,
            "config": {
                "seq_length": self.seq_length,
                "hidden_dim": self.hidden_dim,
                "n_layers": self.n_layers,
                "dropout": self.dropout,
                "input_dim": self.network.lstm.input_size if self.network else None,
            },
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
        }
        torch.save(save_dict, path)

    @classmethod
    def load(cls, path: str) -> "LSTMModel":
        data = torch.load(path, map_location="cpu", weights_only=False)
        config = data["config"]

        obj = cls(
            seq_length=config["seq_length"],
            hidden_dim=config["hidden_dim"],
            n_layers=config["n_layers"],
            dropout=config["dropout"],
        )
        obj.scaler = data["scaler"]
        obj.train_losses = data.get("train_losses", [])
        obj.val_losses = data.get("val_losses", [])

        if config["input_dim"] and data["network_state"]:
            obj.network = LSTMNetwork(
                input_dim=config["input_dim"],
                hidden_dim=config["hidden_dim"],
                n_layers=config["n_layers"],
                dropout=config["dropout"],
            )
            obj.network.load_state_dict(data["network_state"])
            obj.is_fitted = True

        return obj
