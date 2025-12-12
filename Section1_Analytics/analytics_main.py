import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import glob
import os

# Configuration
DATA_DIR = '../Data'
OUTPUT_DIR = 'plots'
os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_data():
    files = glob.glob(os.path.join(DATA_DIR, '*.csv'))
    if not files:
        print("No CSV file found in Data directory.")
        return None
    
    # Assuming the first CSV is the target
    filepath = files[0]
    print(f"Loading data from {filepath}...")
    df = pd.read_csv(filepath)
    return df

def infer_mode(current):
    # Threshold for Idle can be adjusted. Assuming near-zero is < 10mA or similar?
    # User said: Positive=Charging, Negative=Discharging, Zero (near-zero)=Idle
    # Let's use a small epsilon for float comparison if needed, or simple thresholds
    
    if current > 0.05: # Buffer for noise
        return 'Charging'
    elif current < -0.05:
        return 'Discharging'
    else:
        return 'Idle'

def analyze_sessions(df):
    print("Identifying sessions...")
    
    # Create 'Mode' column if not exists or override based on Current
    df['Mode'] = df['Current(mA)'].apply(infer_mode)
    
    # Identify session changes
    # A new session starts when the Mode changes compared to the previous row
    df['Session_ID'] = (df['Mode'] != df['Mode'].shift(1)).cumsum()
    
    # Aggregation
    sessions = df.groupby('Session_ID').agg(
        Mode=('Mode', 'first'),
        Duration_Steps=('Mode', 'count'), # Assuming unit time steps
        Avg_Voltage=('Voltage(mV)', 'mean'),
        Avg_Current=('Current(mA)', 'mean'),
        Avg_Capacity=('Capacity(mAh)', 'mean'),
        Start_Index=('Mode', lambda x: x.index[0]),
        End_Index=('Mode', lambda x: x.index[-1])
    ).reset_index()
    
    return sessions, df

def additional_features(df):
    print("Calculating additional features...")
    # Power = V * I (mV * mA = microWatts? -> /1e6 for Watts or just keep raw scale)
    # Let's keep it simple: Power = Voltage * Current
    df['Power'] = df['Voltage(mV)'] * df['Current(mA)']
    
    # dV/dt and dI/dt (assuming dt=1 step)
    df['dV'] = df['Voltage(mV)'].diff()
    df['dI'] = df['Current(mA)'].diff()
    
    return df

def generate_visualizations(df, sessions):
    print("Generating visualizations...")
    sns.set_theme(style="whitegrid")
    
    # 1. Mode Counts
    plt.figure(figsize=(10, 6))
    sns.countplot(x='Mode', data=sessions)
    plt.title('Number of Sessions per Mode')
    plt.savefig(f'{OUTPUT_DIR}/session_counts.png')
    plt.close()
    
    # 2. Total Duration per Mode
    # Assuming 1 step = 1 unit time
    duration_per_mode = sessions.groupby('Mode')['Duration_Steps'].sum().reset_index()
    plt.figure(figsize=(10, 6))
    sns.barplot(x='Mode', y='Duration_Steps', data=duration_per_mode)
    plt.title('Total Duration (Steps) per Mode')
    plt.savefig(f'{OUTPUT_DIR}/total_duration.png')
    plt.close()
    
    # 3. Distributions
    for col in ['Avg_Voltage', 'Avg_Current', 'Avg_Capacity']:
        plt.figure(figsize=(12, 6))
        sns.boxplot(x='Mode', y=col, data=sessions)
        plt.title(f'Distribution of {col} per Mode')
        plt.savefig(f'{OUTPUT_DIR}/dist_{col}.png')
        plt.close()
        
    # 4. Time Series (Sample - first 5000 points to avoid clutter)
    subset = df.head(5000)
    plt.figure(figsize=(15, 8))
    plt.plot(subset.index, subset['Voltage(mV)'], label='Voltage (mV)', alpha=0.7)
    plt.plot(subset.index, subset['Current(mA)'], label='Current (mA)', alpha=0.7)
    plt.legend()
    plt.title('Voltage and Current over Time (First 5000 points)')
    plt.savefig(f'{OUTPUT_DIR}/time_series_sample.png')
    plt.close()

def main():
    df = load_data()
    if df is None:
        return
        
    df = additional_features(df)
    sessions, df = analyze_sessions(df)
    
    # Console Report
    print("="*40)
    print("ANALYTICS REPORT")
    print("="*40)
    
    print("\n1. Total Number of Sessions:")
    print(sessions['Mode'].value_counts())
    
    print("\n2. Total Duration (in steps) per Mode:")
    print(sessions.groupby('Mode')['Duration_Steps'].sum())
    
    print("\n3. Average Parameter Values per Mode:")
    print(sessions.groupby('Mode')[['Avg_Voltage', 'Avg_Current', 'Avg_Capacity']].mean())
    
    generate_visualizations(df, sessions)
    print(f"\nVisualizations saved to {OUTPUT_DIR}/")

if __name__ == "__main__":
    main()
