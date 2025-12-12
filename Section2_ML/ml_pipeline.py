import pandas as pd
import numpy as np
import glob
import os
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import time

from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

# Try importing xgboost/lightgbm
try:
    from xgboost import XGBRegressor
except ImportError:
    XGBRegressor = None

# Configuration
DATA_DIR = '../Data'
EXPERIMENT_DIR = 'experiments'
timestamp = time.strftime("%Y%m%d-%H%M%S")
RUN_DIR = os.path.join(EXPERIMENT_DIR, f'run_{timestamp}')
os.makedirs(RUN_DIR, exist_ok=True)

def load_data():
    files = glob.glob(os.path.join(DATA_DIR, '*.csv'))
    if not files:
        print("No CSV file found in Data directory.")
        return None
    
    filepath = files[0]
    print(f"Loading data from {filepath}...")
    df = pd.read_csv(filepath)
    return df

def preprocess_and_engineer(df):
    print("Preprocessing and Feature Engineering...")
    
    # 1. Cleaning
    df = df.dropna().copy()
    
    # 2. Basic Features
    # Power
    df['Power'] = df['Voltage(mV)'] * df['Current(mA)']
    
    # Flag for Mode
    df['Is_Charging'] = (df['Current(mA)'] > 10).astype(int)
    df['Is_Discharging'] = (df['Current(mA)'] < -10).astype(int)
    
    # 3. Rolling Statistics (Time-series context)
    windows = [5000, 10000] # Increased window size for high-frequency data
    cols_to_roll = ['Voltage(mV)', 'Current(mA)', 'Capacity(mAh)']
    
    for w in windows:
        for col in cols_to_roll:
            df[f'{col}_roll_mean_{w}'] = df[col].rolling(window=w).mean()
            df[f'{col}_roll_std_{w}'] = df[col].rolling(window=w).std()
            
    # Sample down for speed if dataset is huge, but keep enough for time series
    # Dataset is ~600k rows. 
    # Let's keep all, but potentially drop initial NaNs
    df = df.dropna()
    
    return df

def get_models():
    models = {
        'Linear Regression': LinearRegression(),
        'Decision Tree': DecisionTreeRegressor(random_state=42, max_depth=10),
        'Random Forest': RandomForestRegressor(n_estimators=50, max_depth=15, random_state=42, n_jobs=-1), 
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=42),
    }
    
    # MLP might scale poorly on 600k rows without batching, maybe skip for "quick" production run or use small iter
    models['MLP'] = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=200, random_state=42, early_stopping=True)

    if XGBRegressor:
        models['XGBoost'] = XGBRegressor(n_estimators=100, max_depth=6, random_state=42, n_jobs=-1)
        
    return models

def plot_predictions(y_true, y_pred, model_name, split_idx):
    plt.figure(figsize=(10, 6))
    plt.plot(y_true.values, label='Actual Predictions', alpha=0.7)
    plt.plot(y_pred, label='Predicted', alpha=0.7)
    plt.title(f'{model_name} - Split {split_idx} - Actual vs Predicted')
    plt.legend()
    plt.savefig(f'{RUN_DIR}/{model_name}_split{split_idx}_pred.png')
    plt.close()

def plot_residuals(y_true, y_pred, model_name, split_idx):
    residuals = y_true - y_pred
    plt.figure(figsize=(10, 6))
    sns.histplot(residuals, kde=True)
    plt.title(f'{model_name} - Split {split_idx} - Residuals Distribution')
    plt.savefig(f'{RUN_DIR}/{model_name}_split{split_idx}_residuals.png')
    plt.close()
    
    plt.figure(figsize=(10, 6))
    plt.scatter(y_pred, residuals, alpha=0.5)
    plt.axhline(0, color='r', linestyle='--')
    plt.xlabel('Predicted')
    plt.ylabel('Residuals')
    plt.title(f'{model_name} - Split {split_idx} - Residuals vs Predicted')
    plt.savefig(f'{RUN_DIR}/{model_name}_split{split_idx}_resid_scatter.png')
    plt.close()

def evaluate_models(df):
    target = 'Cycles'
    # Drop columns that are cheat or text
    drop_cols = [target, 'Status', 'Mode', 'Session_ID'] 
    
    # Select numeric
    numeric_df = df.select_dtypes(include=[np.number])
    X = numeric_df.drop(columns=[c for c in drop_cols if c in numeric_df.columns])
    y = numeric_df[target]
    
    print(f"Features used: {list(X.columns)}")
    
    # Save feature correlation matrix
    plt.figure(figsize=(12, 10))
    sns.heatmap(X.corr(), annot=False, cmap='coolwarm')
    plt.title('Feature Correlation Matrix')
    plt.savefig(f'{RUN_DIR}/feature_correlation.png')
    plt.close()
    
    # Time Series Split
    # Since dataset is large, maybe use fewer splits
    tscv = TimeSeriesSplit(n_splits=3) 
    
    results = []
    
    models = get_models()
    
    best_mae = float('inf')
    best_model_obj = None
    best_model_name = ""
    
    for name, model in models.items():
        print(f"Training {name}...")
        
        fold_metrics = {'MAE': [], 'MSE': [], 'RMSE': [], 'R2': []}
        
        # Pipeline
        if name in ['Linear Regression', 'MLP']:
            est = Pipeline([('scaler', StandardScaler()), ('model', model)])
        else:
            est = model
            
        fold_idx = 0
        for train_index, test_index in tscv.split(X):
            fold_idx += 1
            X_train, X_test = X.iloc[train_index], X.iloc[test_index]
            y_train, y_test = y.iloc[train_index], y.iloc[test_index]
            
            est.fit(X_train, y_train)
            preds = est.predict(X_test)
            
            # Metrics
            mae = mean_absolute_error(y_test, preds)
            mse = mean_squared_error(y_test, preds)
            rmse = np.sqrt(mse)
            r2 = r2_score(y_test, preds)
            
            fold_metrics['MAE'].append(mae)
            fold_metrics['MSE'].append(mse)
            fold_metrics['RMSE'].append(rmse)
            fold_metrics['R2'].append(r2)
            
            # Plotting for the last fold only to save time/space, or all folds? 
            # Let's do last fold to prevent clutter, or maybe just one representative.
            if fold_idx == 3: 
                plot_predictions(y_test, preds, name, fold_idx)
                plot_residuals(y_test, preds, name, fold_idx)
        
        # Average metrics
        avg_mae = np.mean(fold_metrics['MAE'])
        
        if avg_mae < best_mae:
            best_mae = avg_mae
            best_model_obj = est
            best_model_name = name
            
        results.append({
            'Model': name,
            'MAE': avg_mae,
            'MSE': np.mean(fold_metrics['MSE']),
            'RMSE': np.mean(fold_metrics['RMSE']),
            'R2': np.mean(fold_metrics['R2'])
        })
        
        # Save feature importance for tree models for the last fold
        if name in ['Random Forest', 'Decision Tree', 'Gradient Boosting', 'XGBoost']:
            # Handle pipeline vs raw
            if isinstance(est, Pipeline):
                m = est.named_steps['model']
            else:
                m = est
                
            if hasattr(m, 'feature_importances_'):
                fi = pd.DataFrame({
                    'Feature': X.columns,
                    'Importance': m.feature_importances_
                }).sort_values('Importance', ascending=False)
                
                plt.figure(figsize=(10, 8))
                sns.barplot(x='Importance', y='Feature', data=fi.head(20))
                plt.title(f'Feature Importance - {name}')
                plt.tight_layout()
                plt.savefig(f'{RUN_DIR}/{name}_feature_importance.png')
                plt.close()

    # Save Results
    results_df = pd.DataFrame(results)
    results_df.to_csv(f'{RUN_DIR}/metrics_summary.csv', index=False)
    
    # Save Best Model
    if best_model_obj:
        print(f"Saving best model: {best_model_name}")
        joblib.dump(best_model_obj, f'{RUN_DIR}/best_model_{best_model_name.replace(" ", "_")}.pkl')
        
    return results_df

def main():
    print(f"Starting Experiment: {timestamp}")
    print(f"Artifacts will be saved to: {RUN_DIR}")
    
    df = load_data()
    if df is None:
        return
        
    # Preprocessing
    df = preprocess_and_engineer(df)
    
    # Evaluation
    results_df = evaluate_models(df)
    
    print("\n" + "="*40)
    print("MODEL PERFORMANCE REPORT")
    print("="*40)
    print(results_df.sort_values('MAE'))
    
    # Save report text
    with open(f'{RUN_DIR}/final_report.txt', 'w') as f:
        f.write("Model Performance Report\n")
        f.write("========================\n")
        f.write(results_df.sort_values('MAE').to_string())

if __name__ == "__main__":
    main()
