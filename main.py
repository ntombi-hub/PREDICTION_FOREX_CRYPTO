"""
Main execution script for Forex Prediction System
"""
import pandas as pd
import numpy as np
from src.data_fetcher import get_forex_data
from src.technical_indicators import TechnicalIndicators, create_features
from src.ml_model import MLPredictor, train_multiple_models
from src.backtester import BacktestEngine, generate_signals
import json
import os

def main():
    """Run complete forex prediction pipeline"""
    
    print("="*60)
    print("FOREX TREND PREDICTION SYSTEM")
    print("="*60)
    
    # Configuration
    pair = 'EURUSD'
    model_type = 'random_forest'
    initial_balance = 10000
    
    print(f"\nConfiguration:")
    print(f"  Forex Pair: {pair}")
    print(f"  Model Type: {model_type}")
    print(f"  Initial Balance: ${initial_balance}")
    
    # 1. Fetch data
    print("\n" + "="*60)
    print("STEP 1: Fetching Data")
    print("="*60)
    try:
        data = get_forex_data(pair=pair, use_cache=True)
        print(f"Data shape: {data.shape}")
        print(f"Date range: {data.index[0].date()} to {data.index[-1].date()}")
    except Exception as e:
        print(f"Error fetching data: {e}")
        return
    
    # 2. Add technical indicators
    print("\n" + "="*60)
    print("STEP 2: Calculating Technical Indicators")
    print("="*60)
    data = TechnicalIndicators.add_all_indicators(data)
    print(f"Added {len(data.columns)} columns with indicators")
    print(f"Columns: {list(data.columns)}")
    
    # 3. Create features
    print("\n" + "="*60)
    print("STEP 3: Creating Features")
    print("="*60)
    X, y = create_features(data, lookback=20)
    print(f"Features shape: {X.shape}")
    print(f"Target distribution:\n{y.value_counts()}")
    
    # 4. Train model
    print("\n" + "="*60)
    print("STEP 4: Training Models")
    print("="*60)
    
    # Train multiple models to compare
    all_results = train_multiple_models(X, y)
    print("\nModel Comparison:")
    for model_name, metrics in all_results.items():
        print(f"\n{model_name}:")
        for metric, value in metrics.items():
            if isinstance(value, float):
                print(f"  {metric}: {value:.4f}")
    
    # Train selected model
    print(f"\nTraining selected model: {model_type}")
    predictor = MLPredictor(model_type=model_type)
    metrics = predictor.train(X, y)
    
    # Save model
    os.makedirs('models', exist_ok=True)
    model_path = f'models/{pair}_{model_type}.pkl'
    predictor.save(model_path)
    
    # 5. Generate signals
    print("\n" + "="*60)
    print("STEP 5: Generating Trading Signals")
    print("="*60)
    signals = generate_signals(data, use_ml=True, ml_predictor=predictor, X=X)
    buy_signals = (signals == 1).sum()
    sell_signals = (signals == -1).sum()
    print(f"Buy signals: {buy_signals}")
    print(f"Sell signals: {sell_signals}")
    
    # 6. Run backtest
    print("\n" + "="*60)
    print("STEP 6: Running Backtest")
    print("="*60)
    engine = BacktestEngine(initial_balance=initial_balance)
    backtest_results = engine.run(data, signals)
    
    print(f"\nBacktest Results:")
    print(f"  Initial Balance: ${backtest_results['initial_balance']:,.2f}")
    print(f"  Final Balance: ${backtest_results['final_balance']:,.2f}")
    print(f"  Total Return: {backtest_results['total_return_pct']:.2f}%")
    print(f"  Annual Return: {backtest_results['annual_return_pct']:.2f}%")
    print(f"  Total Trades: {backtest_results['total_trades']}")
    print(f"  Win Rate: {backtest_results['win_rate']:.2f}%")
    print(f"  Sharpe Ratio: {backtest_results['sharpe_ratio']:.4f}")
    print(f"  Max Drawdown: {backtest_results['max_drawdown_pct']:.2f}%")
    
    # Save results
    print("\n" + "="*60)
    print("STEP 7: Saving Results")
    print("="*60)
    
    os.makedirs('results', exist_ok=True)
    
    # Save metrics
    results_summary = {
        'pair': pair,
        'model_type': model_type,
        'model_metrics': metrics,
        'backtest_results': {
            k: v for k, v in backtest_results.items() 
            if k != 'trades' and not isinstance(v, pd.DataFrame)
        }
    }
    
    with open('results/summary.json', 'w') as f:
        json.dump(results_summary, f, indent=2)
    print("Summary saved to results/summary.json")
    
    # Save trades
    if not backtest_results['trades'].empty:
        backtest_results['trades'].to_csv('results/trades.csv', index=False)
        print("Trades saved to results/trades.csv")
    
    # Save data with predictions
    data['signal'] = signals
    if len(X) > 0:
        data.loc[X.index, 'prediction'] = predictor.predict(X)
        data.loc[X.index, 'prediction_prob'] = predictor.predict_proba(X)
    data.to_csv('results/predictions.csv')
    print("Predictions saved to results/predictions.csv")
    
    print("\n" + "="*60)
    print("ANALYSIS COMPLETE")
    print("="*60)
    
    return data, predictor, backtest_results


if __name__ == '__main__':
    data, predictor, results = main()
