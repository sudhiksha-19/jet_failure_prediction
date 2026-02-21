
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

DATA_DIR = '../data'
TRAIN_FILE = os.path.join(DATA_DIR, 'train_FD001.txt')

def load_cmapss(path, n_settings=3):
    df = pd.read_csv(path, sep='\s+', header=None)
    n_cols = df.shape[1]
    n_sensors = n_cols - 2 - n_settings
    col_names = ['unit', 'cycle'] + [f'op_setting_{i+1}' for i in range(n_settings)] + [f'sensor_{i+1}' for i in range(n_sensors)]
    df.columns = col_names
    return df

def add_rul(df):
    max_cycle = df.groupby('unit')['cycle'].max().to_dict()
    df['RUL'] = df.apply(lambda r: max_cycle[r['unit']] - r['cycle'], axis=1)
    return df

def map_rul_to_class(rul, normal_thresh=50, warn_thresh=20):
    if rul > normal_thresh: return 0
    elif rul > warn_thresh: return 1
    else: return 2

def main():
    df = load_cmapss(TRAIN_FILE)
    df = add_rul(df)
    df['label'] = df['RUL'].apply(map_rul_to_class)
    print("Dataset shape:", df.shape)
    print("Columns:", df.columns.tolist())
    print("Units:", df['unit'].nunique())
    print("Label distribution:\n", df['label'].value_counts())

    plt.figure(figsize=(10,4))
    sns.countplot(x='label', data=df)
    plt.title('Label counts (0=Normal,1=Warning,2=Fault)')
    plt.show()

    sample_unit = df['unit'].sample(1).iloc[0]
    unit_df = df[df['unit']==sample_unit].sort_values('cycle')
    plt.figure(figsize=(12,5))
    plt.plot(unit_df['cycle'], unit_df['sensor_1'], label='sensor_1')
    plt.plot(unit_df['cycle'], unit_df['sensor_2'], label='sensor_2')
    plt.xlabel('cycle'); plt.ylabel('reading')
    plt.title(f'Unit {sample_unit} sensor_1/2 over cycles')
    plt.legend()
    plt.show()

if __name__ == '__main__':
    main()

