"""
Example Jupyter notebook for interactive analysis
This notebook guides you through using the Forex Prediction System
"""

# Cell 1: Import and setup
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from src.data_fetcher import get_forex_data
from src.technical_indicators import TechnicalIndicators, create_features
from src.ml_model import MLPredictor
from src.backtester import BacktestEngine, generate_signals

# Cell 2: Load data
pair = 'EURUSD'
data = get_forex_data(pair=pair, use_cache=True)
print(f"Loaded {len(data)} rows of {pair} data")
print(data.head())

# Cell 3: Visualize price action
fig = go.Figure()
fig.add_trace(go.Scatter(x=data.index, y=data['close'], name='Close Price'))
fig.add_trace(go.Scatter(x=data.index, y=data['open'], name='Open Price'))
fig.update_layout(title=f'{pair} Price Action', hovermode='x unified')
fig.show()

# Cell 4: Add technical indicators
data = TechnicalIndicators.add_all_indicators(data)
print(f"Added {len(data.columns)} columns")

# Cell 5: Plot technical indicators
fig, axes = plt.subplots(3, 2, figsize=(14, 10))

# RSI
axes[0, 0].plot(data.index, data['rsi_14'])
axes[0, 0].axhline(y=30, color='r', linestyle='--', alpha=0.5)
axes[0, 0].axhline(y=70, color='r', linestyle='--', alpha=0.5)
axes[0, 0].set_title('RSI 14')

# MACD
axes[0, 1].plot(data.index, data['macd'], label='MACD')
axes[0, 1].plot(data.index, data['macd_signal'], label='Signal')
axes[0, 1].fill_between(data.index, data['macd_hist'], alpha=0.3, label='Histogram')
axes[0, 1].set_title('MACD')
axes[0, 1].legend()

# Moving Averages
axes[1, 0].plot(data.index, data['close'], alpha=0.5, label='Price')
axes[1, 0].plot(data.index, data['sma_20'], label='SMA 20')
axes[1, 0].plot(data.index, data['sma_50'], label='SMA 50')
axes[1, 0].set_title('Moving Averages')
axes[1, 0].legend()

# Bollinger Bands
axes[1, 1].plot(data.index, data['close'], label='Price')
axes[1, 1].fill_between(data.index, data['bb_upper'], data['bb_lower'], alpha=0.3, label='BB')
axes[1, 1].set_title('Bollinger Bands')
axes[1, 1].legend()

# ATR
axes[2, 0].plot(data.index, data['atr_14'])
axes[2, 0].set_title('ATR 14')

# Stochastic
axes[2, 1].plot(data.index, data['stoch_k'], label='K')
axes[2, 1].plot(data.index, data['stoch_d'], label='D')
axes[2, 1].axhline(y=20, color='r', linestyle='--', alpha=0.5)
axes[2, 1].axhline(y=80, color='r', linestyle='--', alpha=0.5)
axes[2, 1].set_title('Stochastic')
axes[2, 1].legend()

plt.tight_layout()
plt.show()

# Cell 6: Create features and train model
X, y = create_features(data, lookback=20)
print(f"Features shape: {X.shape}")
print(f"Target distribution:\n{y.value_counts()}")

# Cell 7: Train model
predictor = MLPredictor(model_type='random_forest')
metrics = predictor.train(X, y)
print("Model Performance:")
for metric, value in metrics.items():
    print(f"  {metric}: {value:.4f}")

# Cell 8: Generate signals
signals = generate_signals(data, use_ml=True, ml_predictor=predictor)
print(f"Buy signals: {(signals == 1).sum()}")
print(f"Sell signals: {(signals == -1).sum()}")

# Cell 9: Plot signals
fig = go.Figure()
fig.add_trace(go.Scatter(x=data.index, y=data['close'], name='Price', mode='lines'))

# Add buy signals
buy_dates = data.index[signals == 1]
buy_prices = data.loc[buy_dates, 'close']
fig.add_trace(go.Scatter(x=buy_dates, y=buy_prices, mode='markers', name='Buy', 
                         marker=dict(size=10, color='green')))

# Add sell signals
sell_dates = data.index[signals == -1]
sell_prices = data.loc[sell_dates, 'close']
fig.add_trace(go.Scatter(x=sell_dates, y=sell_prices, mode='markers', name='Sell',
                         marker=dict(size=10, color='red')))

fig.update_layout(title=f'{pair} Trading Signals', hovermode='x unified')
fig.show()

# Cell 10: Run backtest
engine = BacktestEngine(initial_balance=10000)
results = engine.run(data, signals)

print("Backtest Results:")
print(f"  Initial: ${results['initial_balance']:,.2f}")
print(f"  Final: ${results['final_balance']:,.2f}")
print(f"  Return: {results['total_return_pct']:.2f}%")
print(f"  Sharpe Ratio: {results['sharpe_ratio']:.4f}")
print(f"  Win Rate: {results['win_rate']:.2f}%")
print(f"  Max Drawdown: {results['max_drawdown_pct']:.2f}%")

# Cell 11: View trades
trades_df = results['trades']
print(f"\nFirst 10 trades:")
print(trades_df.head(10))

# Cell 12: Save results
results['trades'].to_csv('results/trades.csv', index=False)
predictor.save('models/eurusd_rf.pkl')
print("Results saved!")
