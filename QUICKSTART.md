# Quick Start Guide for Forex Prediction System

## 5-Minute Setup

### Step 1: Install Dependencies
```bash
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Step 2: Run the System
```bash
python main.py
```

Done! Results will be saved to the `/results` folder.

---

## Understanding the Output

After running `main.py`, you'll see:

### 1. **Model Comparison**
```
Model Comparison:

random_forest:
  accuracy: 0.5234
  precision: 0.5126
  recall: 0.4892
  f1: 0.5006

gradient_boost:
  accuracy: 0.5412
  precision: 0.5301
  recall: 0.5089
  f1: 0.5193
```
Higher values are better. F1 score is a good overall metric.

### 2. **Backtest Results**
```
Backtest Results:
  Initial Balance: $10,000.00
  Final Balance: $12,345.67
  Total Return: 23.46%
  Annual Return: 4.69%
  Total Trades: 45
  Win Rate: 55.56%
  Sharpe Ratio: 0.8234
  Max Drawdown: -8.45%
```

- **Total Return**: How much profit you made
- **Win Rate**: % of profitable trades
- **Sharpe Ratio**: Risk-adjusted returns (higher is better)
- **Max Drawdown**: Worst peak-to-trough decline

### 3. **Output Files**
- `results/summary.json` - Model metrics and backtest stats
- `results/trades.csv` - Individual trades with entry/exit prices
- `results/predictions.csv` - Historical predictions and signals

---

## Customization

### Change Forex Pair
Edit `main.py`:
```python
pair = 'GBPUSD'  # Change from EURUSD to GBP/USD
```

### Change ML Model
```python
model_type = 'gradient_boost'  # Options: 'random_forest', 'gradient_boost', 'logistic'
```

### Adjust Backtest Parameters
```python
engine = BacktestEngine(
    initial_balance=50000,    # Start with $50k
    commission=0.0002         # 0.02% commission
)
results = engine.run(data, signals, stop_loss=0.03, take_profit=0.05)
```

---

## Key Concepts

### Technical Indicators
- **RSI**: Shows if asset is overbought (>70) or oversold (<30)
- **MACD**: Indicates trend changes
- **Moving Averages**: Show direction of trend
- **Bollinger Bands**: Show volatility and extremes

### Trading Signals
- **Buy (1)**: When technical indicators align (RSI low + MACD crossing)
- **Sell (-1)**: When indicators suggest reversal (RSI high + MACD crossing)
- **Hold (0)**: When indicators are neutral

### Model Performance
- **Accuracy**: % of correct predictions
- **Precision**: Of predicted buys, how many were correct
- **Recall**: Of actual price increases, how many we caught
- **F1 Score**: Balance between precision and recall

---

## Tips for Better Results

1. **Use More Data**: Change `years=5` to `years=10` in `config.py`
2. **Optimize Parameters**: Adjust stop loss/take profit in backtest
3. **Try Different Models**: Compare random_forest, gradient_boost, logistic
4. **Test Multiple Pairs**: EURUSD, GBPUSD, USDJPY often have better signals
5. **Feature Engineering**: Add more technical indicators in `technical_indicators.py`

---

## Troubleshooting

### "No data found"
- Check internet connection
- Verify pair name is correct
- Try again later (API might be temporarily unavailable)

### "Model not trained"
- Run the full `main.py` pipeline first
- Don't skip training steps

### Low accuracy
- More data often helps: increase `years`
- Try different model types
- Add more technical indicators
- Adjust feature lookback period

---

## Next Steps

1. ✅ Run `python main.py` to get baseline results
2. ✅ Review `results/summary.json` for performance
3. ✅ Explore `results/trades.csv` to see individual trades
4. ✅ Modify `main.py` to test different parameters
5. ✅ Run Jupyter notebook for interactive analysis

---

## Resources

- **Yahoo Finance Data**: https://finance.yahoo.com/
- **Technical Analysis Guide**: https://www.investopedia.com/terms/t/technical-analysis.asp
- **Backtesting Best Practices**: https://www.investopedia.com/terms/b/backtesting.asp
- **Machine Learning for Trading**: https://scikit-learn.org/

---

## Disclaimer

⚠️ **Trading forex involves substantial risk.** This system is for educational purposes only.
Past performance does not guarantee future results. Never risk money you can't afford to lose.

---

Need help? Check the README.md for detailed documentation!
