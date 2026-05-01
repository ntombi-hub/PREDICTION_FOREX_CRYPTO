# Forex Trend Prediction System

A complete machine learning and technical analysis system for predicting forex price trends with backtesting capabilities.

## Features

- **Data Fetching**: Automatically download forex data using Yahoo Finance
- **Technical Analysis**: Calculate 10+ technical indicators (RSI, MACD, Bollinger Bands, ATR, Stochastic, etc.)
- **Machine Learning**: Multiple ML models (Random Forest, Gradient Boosting, Logistic Regression, LSTM)
- **Hybrid Signals**: Combine technical analysis with ML predictions
- **Backtesting**: Full backtesting engine with stop loss, take profit, and performance metrics
- **Performance Metrics**: Sharpe ratio, max drawdown, win rate, accuracy, etc.

## Project Structure

```
PREDICTION_FOREX_CRYPTO/
├── data/                    # Downloaded forex data (CSV)
├── models/                  # Trained ML models
├── notebooks/               # Jupyter notebooks for analysis
├── results/                 # Backtest results and predictions
├── src/                     # Source code modules
│   ├── data_fetcher.py     # Fetch forex data
│   ├── technical_indicators.py  # Calculate indicators
│   ├── ml_model.py         # ML models and training
│   └── backtester.py       # Backtesting engine
├── main.py                 # Main execution script
├── requirements.txt        # Python dependencies
└── README.md              # This file
```

## Installation

1. Create a Python virtual environment:
```bash
python -m venv venv
.\venv\Scripts\Activate.ps1  # On Windows
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Quick Start

Run the complete pipeline:
```bash
python main.py
```

This will:
1. Fetch 5 years of EUR/USD data
2. Calculate technical indicators
3. Create ML features
4. Train multiple models and compare
5. Generate trading signals
6. Run backtest with performance metrics
7. Save results to `/results` folder

## Supported Forex Pairs

- EURUSD (Euro/US Dollar)
- GBPUSD (British Pound/US Dollar)
- USDJPY (US Dollar/Japanese Yen)
- USDCHF (US Dollar/Swiss Franc)
- AUDUSD (Australian Dollar/US Dollar)
- NZDUSD (New Zealand Dollar/US Dollar)
- USDCAD (US Dollar/Canadian Dollar)

## Technical Indicators

The system calculates the following indicators:

### Trend Indicators
- Simple Moving Average (SMA 20, 50)
- Exponential Moving Average (EMA 12, 26)

### Momentum Indicators
- Relative Strength Index (RSI 14)
- MACD (Moving Average Convergence Divergence)

### Volatility Indicators
- Bollinger Bands
- Average True Range (ATR 14)

### Other
- Stochastic Oscillator
- Daily Returns
- Log Returns

## Machine Learning Models

### Supported Models
1. **Random Forest**: Fast, interpretable, good baseline
2. **Gradient Boosting**: Often best performance
3. **Logistic Regression**: Simple, fast
4. **LSTM**: Neural network for sequential data (experimental)

### Model Training
- Features use technical indicators with 20-period lookback
- Split: 80% train, 20% test
- Scaled with StandardScaler
- Cross-validation available

## Backtesting

### Features
- Stop loss and take profit
- Position management
- Commission included
- Equity curve tracking
- Max drawdown calculation

### Performance Metrics
- Total return %
- Annual return %
- Sharpe ratio
- Maximum drawdown
- Win rate
- Number of trades

## Output Files

After running `main.py`, results are saved to `/results`:

- **summary.json**: Model and backtest metrics
- **trades.csv**: List of all trades with entry/exit prices and P&L
- **predictions.csv**: Historical data with ML predictions and signals

## Configuration

Edit `main.py` to customize:

```python
pair = 'EURUSD'              # Forex pair
model_type = 'random_forest' # ML model
initial_balance = 10000      # Starting capital
```

## Advanced Usage

### Training a Specific Model
```python
from src.ml_model import MLPredictor

predictor = MLPredictor(model_type='gradient_boost')
predictor.train(X, y)
predictor.save('models/my_model.pkl')
```

### Running Backtest with Custom Parameters
```python
from src.backtester import BacktestEngine

engine = BacktestEngine(initial_balance=50000, commission=0.0005)
results = engine.run(data, signals, stop_loss=0.03, take_profit=0.05)
```

### Using Cached Data
```python
from src.data_fetcher import get_forex_data

data = get_forex_data(pair='GBPUSD', use_cache=True)
```

## Performance Tips

1. **Feature Selection**: Remove low-correlation features to reduce training time
2. **Hyperparameter Tuning**: Use GridSearchCV for optimal parameters
3. **Data Validation**: Always check data quality and missing values
4. **Model Comparison**: Test multiple models before selecting one
5. **Backtesting**: Validate on out-of-sample data

## Disclaimer

**This system is for educational purposes only.** Trading forex involves substantial risk. 
Past performance does not guarantee future results. Never trade with money you cannot afford to lose.
Always use proper risk management and consult with a financial advisor.

## Future Improvements

- [ ] Real-time predictions and alerts
- [ ] Multi-timeframe analysis
- [ ] Portfolio optimization
- [ ] Deep reinforcement learning
- [ ] Web dashboard
- [ ] API integration for live trading
- [ ] More forex pairs and cryptocurrencies

## Contributing

Feel free to submit issues, fork the repository, and create pull requests for any improvements.

## License

This project is open source and available under the MIT License.
