"""Deep learning models and training loop for RUL regression."""
import copy
import random
import time

import numpy as np
import torch
import torch.nn as nn

RUL_SCALE = 125.0   # targets are divided by this during training


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class LSTMRegressor(nn.Module):
    def __init__(self, n_features, hidden=64, layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(32, 1))

    def forward(self, x):                      # x: (batch, time, features)
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).squeeze(-1)


class CNN1DRegressor(nn.Module):
    def __init__(self, n_features, window, channels=64, kernel=5, dropout=0.2):
        super().__init__()
        pad = kernel // 2
        self.conv = nn.Sequential(
            nn.Conv1d(n_features, channels, kernel, padding=pad), nn.ReLU(),
            nn.Conv1d(channels, channels, kernel, padding=pad), nn.ReLU(),
            nn.Conv1d(channels, channels, kernel, padding=pad), nn.ReLU())
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout),
                                  nn.Linear(channels * window, 64), nn.ReLU(),
                                  nn.Linear(64, 1))

    def forward(self, x):
        return self.head(self.conv(x.transpose(1, 2))).squeeze(-1)


class CNNLSTMRegressor(nn.Module):
    def __init__(self, n_features, channels=64, kernel=5, hidden=64, dropout=0.2):
        super().__init__()
        pad = kernel // 2
        self.conv = nn.Sequential(
            nn.Conv1d(n_features, channels, kernel, padding=pad), nn.ReLU(),
            nn.Conv1d(channels, channels, kernel, padding=pad), nn.ReLU())
        self.lstm = nn.LSTM(channels, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x):
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        out, _ = self.lstm(h)
        return self.head(out[:, -1]).squeeze(-1)


class TransformerRegressor(nn.Module):
    """Encoder-only Transformer: linear projection + learned positional embedding,
    pre-norm encoder layers, mean pooling over time, same MLP head as LSTM."""

    def __init__(self, n_features, window, d_model=64, nhead=4, layers=2, ff_mult=2, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(n_features, d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, window, d_model))
        nn.init.normal_(self.pos_emb, std=0.02)
        enc_layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=ff_mult * d_model,
                                               dropout=dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=layers,
                                             enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Linear(d_model, 32), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(32, 1))

    def forward(self, x):                      # x: (batch, time, features)
        h = self.input_proj(x) + self.pos_emb[:, :x.size(1)]
        h = self.norm(self.encoder(h)).mean(dim=1)
        return self.head(h).squeeze(-1)


def build_model(name, n_features, window, **arch):
    if name == 'LSTM':
        return LSTMRegressor(n_features, **arch)
    if name == 'CNN1D':
        return CNN1DRegressor(n_features, window, **arch)
    if name == 'CNN_LSTM':
        return CNNLSTMRegressor(n_features, **arch)
    if name == 'Transformer':
        return TransformerRegressor(n_features, window, **arch)
    raise ValueError(f'unknown model: {name}')


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def predict(model, X, device, batch_size=4096):
    model.eval()
    out = []
    for i in range(0, len(X), batch_size):
        xb = torch.as_tensor(X[i:i + batch_size], device=device)
        out.append(model(xb).float().cpu().numpy())
    return np.concatenate(out) * RUL_SCALE


def train_model(model, X_tr, y_tr, X_va, y_va, device, lr=1e-3, weight_decay=0.0,
                batch_size=256, max_epochs=150, patience=15):
    """AdamW + MSE, LR halved on plateau, early stopping on validation RMSE."""
    model = model.to(device)
    Xt = torch.as_tensor(X_tr, device=device)
    yt = torch.as_tensor(y_tr / RUL_SCALE, dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=5)
    loss_fn = nn.MSELoss()

    best_rmse, best_state, best_epoch, wait = float('inf'), None, 0, 0
    history, t0 = [], time.time()
    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(len(Xt), device=device)
        total = torch.zeros((), device=device)
        for i in range(0, len(perm), batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            loss = loss_fn(model(Xt[idx]), yt[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.detach() * len(idx)

        val_pred = predict(model, X_va, device)
        val_rmse = float(np.sqrt(np.mean((val_pred - y_va) ** 2)))
        sched.step(val_rmse)
        history.append(dict(epoch=epoch, train_loss=total.item() / len(perm), val_rmse=val_rmse))

        if val_rmse < best_rmse - 1e-4:
            best_rmse, best_epoch, wait = val_rmse, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_state)
    return model, dict(best_val_rmse=best_rmse, best_epoch=best_epoch, epochs_run=epoch,
                       train_seconds=time.time() - t0, history=history)
