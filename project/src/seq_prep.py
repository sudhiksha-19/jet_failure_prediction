
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

def make_sequences(df, seq_len=30, feature_cols=None):
    X, y = [], []
    units = df['unit'].unique()
    for u in units:
        u_df = df[df['unit']==u].sort_values('cycle')
        features = u_df[feature_cols].values
        labels = u_df['label'].values
        for end in range(seq_len, len(u_df)+1):
            seq = features[end-seq_len:end]
            lab = labels[end-1]
            X.append(seq)
            y.append(lab)
    return np.array(X), np.array(y)

def scale_features(X_train, X_val=None):
    n_samples, seq_len, n_features = X_train.shape
    scaler = StandardScaler()
    X_flat = X_train.reshape(-1, n_features)
    scaler.fit(X_flat)
    X_train_scaled = scaler.transform(X_flat).reshape(n_samples, seq_len, n_features)
    if X_val is not None:
        n_v = X_val.shape[0]
        X_val_scaled = scaler.transform(X_val.reshape(-1, n_features)).reshape(n_v, seq_len, n_features)
        return X_train_scaled, X_val_scaled, scaler
    return X_train_scaled, scaler

