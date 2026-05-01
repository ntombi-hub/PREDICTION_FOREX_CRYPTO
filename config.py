"""
Configuration file for Forex Prediction System
"""

# Data Configuration
DATA_CONFIG = {
    'pairs': ['EURUSD', 'GBPUSD', 'USDJPY', 'USDCHF', 'AUDUSD', 'NZDUSD', 'USDCAD'],
    'default_pair': 'EURUSD',
    'interval': '1d',  # Daily data
    'years': 5,  # 5 years of historical data
}

# Technical Indicators Configuration
INDICATOR_CONFIG = {
    'sma': [20, 50],
    'ema': [12, 26],
    'rsi': {'period': 14},
    'macd': {'fast': 12, 'slow': 26, 'signal': 9},
    'bollinger': {'period': 20, 'std_dev': 2},
    'atr': {'period': 14},
    'stochastic': {'period': 14, 'smooth_k': 3, 'smooth_d': 3},
}

# ML Model Configuration
MODEL_CONFIG = {
    'lookback': 20,  # Number of periods to look back for features
    'test_size': 0.2,  # 20% test set
    'validation_split': 0.2,  # For LSTM
    'random_state': 42,
    'models': {
        'random_forest': {
            'n_estimators': 100,
            'max_depth': 15,
            'random_state': 42,
        },
        'gradient_boost': {
            'n_estimators': 100,
            'learning_rate': 0.1,
            'random_state': 42,
        },
        'logistic': {
            'max_iter': 1000,
            'random_state': 42,
        },
        'lstm': {
            'epochs': 50,
            'batch_size': 32,
            'lstm_units': 64,
            'dense_units': 32,
        }
    }
}

# Backtesting Configuration
BACKTEST_CONFIG = {
    'initial_balance': 10000,
    'commission': 0.0001,  # 0.01% commission
    'stop_loss': 0.02,     # 2% stop loss
    'take_profit': 0.03,   # 3% take profit
    'position_size': 100,  # Number of units per trade
}

# Signal Generation Configuration
SIGNAL_CONFIG = {
    'use_ml': True,
    'ml_threshold_buy': 0.65,
    'ml_threshold_sell': 0.35,
    'technical_only': {
        'rsi_overbought': 70,
        'rsi_oversold': 30,
    }
}

# Output Configuration
OUTPUT_CONFIG = {
    'data_dir': 'data/',
    'model_dir': 'models/',
    'result_dir': 'results/',
    'notebook_dir': 'notebooks/',
}

# Logging Configuration
LOGGING_CONFIG = {
    'level': 'INFO',
    'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
}
