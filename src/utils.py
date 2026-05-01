"""
Utility functions for the Forex Prediction System
"""
import pandas as pd
import numpy as np
from datetime import datetime
import json

def print_summary(results, model_metrics, pair='EURUSD'):
    """Pretty print summary results"""
    print("\n" + "="*70)
    print(f"FOREX PREDICTION SYSTEM - {pair} ANALYSIS SUMMARY")
    print("="*70)
    
    print("\n📊 MODEL PERFORMANCE")
    print("-" * 70)
    print(f"  Accuracy:  {model_metrics['accuracy']:.4f} ({model_metrics['accuracy']*100:.2f}%)")
    print(f"  Precision: {model_metrics['precision']:.4f}")
    print(f"  Recall:    {model_metrics['recall']:.4f}")
    print(f"  F1 Score:  {model_metrics['f1']:.4f}")
    
    print("\n💰 BACKTEST RESULTS")
    print("-" * 70)
    print(f"  Initial Capital:   ${results['initial_balance']:>12,.2f}")
    print(f"  Final Balance:     ${results['final_balance']:>12,.2f}")
    print(f"  Total Profit/Loss: ${results['final_balance'] - results['initial_balance']:>12,.2f}")
    print(f"  Total Return:      {results['total_return_pct']:>12.2f}%")
    print(f"  Annual Return:     {results['annual_return_pct']:>12.2f}%")
    
    print("\n📈 TRADING STATISTICS")
    print("-" * 70)
    print(f"  Total Trades:      {results['total_trades']:>12d}")
    print(f"  Winning Trades:    {results['winning_trades']:>12d}")
    print(f"  Losing Trades:     {results['losing_trades']:>12d}")
    print(f"  Win Rate:          {results['win_rate']:>12.2f}%")
    
    print("\n⚠️  RISK METRICS")
    print("-" * 70)
    print(f"  Sharpe Ratio:      {results['sharpe_ratio']:>12.4f}")
    print(f"  Max Drawdown:      {results['max_drawdown_pct']:>12.2f}%")
    
    print("\n" + "="*70)


def save_report(data, results, model_metrics, pair='EURUSD', output_dir='results/'):
    """Save comprehensive report"""
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    # Create HTML report
    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Forex Prediction Report - {pair}</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 20px; }}
            h1 {{ color: #333; }}
            table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
            th, td {{ border: 1px solid #ddd; padding: 12px; text-align: left; }}
            th {{ background-color: #4CAF50; color: white; }}
            tr:nth-child(even) {{ background-color: #f2f2f2; }}
            .metric {{ font-weight: bold; color: #4CAF50; }}
            .negative {{ color: red; }}
            .positive {{ color: green; }}
        </style>
    </head>
    <body>
        <h1>Forex Prediction System Report - {pair}</h1>
        <p>Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        
        <h2>Model Performance</h2>
        <table>
            <tr><th>Metric</th><th>Value</th></tr>
            <tr><td>Accuracy</td><td class="metric">{model_metrics['accuracy']:.4f}</td></tr>
            <tr><td>Precision</td><td class="metric">{model_metrics['precision']:.4f}</td></tr>
            <tr><td>Recall</td><td class="metric">{model_metrics['recall']:.4f}</td></tr>
            <tr><td>F1 Score</td><td class="metric">{model_metrics['f1']:.4f}</td></tr>
        </table>
        
        <h2>Backtest Results</h2>
        <table>
            <tr><th>Metric</th><th>Value</th></tr>
            <tr><td>Initial Balance</td><td>${results['initial_balance']:,.2f}</td></tr>
            <tr><td>Final Balance</td><td>${results['final_balance']:,.2f}</td></tr>
            <tr><td>Total Return</td>
                <td class="{'positive' if results['total_return_pct'] > 0 else 'negative'}">
                {results['total_return_pct']:.2f}%
                </td>
            </tr>
            <tr><td>Annual Return</td>
                <td class="{'positive' if results['annual_return_pct'] > 0 else 'negative'}">
                {results['annual_return_pct']:.2f}%
                </td>
            </tr>
            <tr><td>Total Trades</td><td>{results['total_trades']}</td></tr>
            <tr><td>Win Rate</td><td>{results['win_rate']:.2f}%</td></tr>
            <tr><td>Sharpe Ratio</td><td>{results['sharpe_ratio']:.4f}</td></tr>
            <tr><td>Max Drawdown</td><td class="negative">{results['max_drawdown_pct']:.2f}%</td></tr>
        </table>
        
        <p><em>Disclaimer: This report is for educational purposes only. 
        Trading forex involves substantial risk. Past performance does not guarantee future results.</em></p>
    </body>
    </html>
    """
    
    with open(f'{output_dir}report_{pair}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.html', 'w') as f:
        f.write(html_content)


def get_statistics(df):
    """Calculate statistics for a price series"""
    returns = df['close'].pct_change().dropna()
    
    stats = {
        'mean_price': df['close'].mean(),
        'std_price': df['close'].std(),
        'daily_return_mean': returns.mean() * 100,
        'daily_return_std': returns.std() * 100,
        'annual_return': returns.mean() * 252 * 100,
        'annual_volatility': returns.std() * np.sqrt(252) * 100,
        'sharpe_ratio': (returns.mean() / returns.std()) * np.sqrt(252),
        'min_price': df['close'].min(),
        'max_price': df['close'].max(),
        'range': df['close'].max() - df['close'].min(),
    }
    
    return stats


def compare_models(results_dict):
    """Compare multiple model results"""
    print("\n" + "="*80)
    print("MODEL COMPARISON")
    print("="*80)
    print(f"{'Model':<20} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1 Score':<12}")
    print("-"*80)
    
    for model_name, metrics in results_dict.items():
        print(f"{model_name:<20} {metrics['accuracy']:<12.4f} {metrics['precision']:<12.4f} "
              f"{metrics['recall']:<12.4f} {metrics['f1']:<12.4f}")
    
    print("="*80)
    
    # Find best model
    best_model = max(results_dict.items(), key=lambda x: x[1]['f1'])
    print(f"\n🏆 Best Model: {best_model[0]} (F1 Score: {best_model[1]['f1']:.4f})")


def validate_data(df):
    """Validate data integrity"""
    issues = []
    
    if df.empty:
        issues.append("DataFrame is empty")
    
    if df.isnull().any().any():
        null_counts = df.isnull().sum()
        null_cols = null_counts[null_counts > 0]
        issues.append(f"Missing values: {null_cols.to_dict()}")
    
    if (df['high'] < df['low']).any():
        issues.append("High price is less than low price in some rows")
    
    if (df['close'] > df['high']).any() or (df['close'] < df['low']).any():
        issues.append("Close price is outside high-low range in some rows")
    
    if (df['volume'] < 0).any():
        issues.append("Negative volume detected")
    
    if len(issues) == 0:
        print("✅ Data validation passed!")
    else:
        print("⚠️  Data validation issues found:")
        for issue in issues:
            print(f"   - {issue}")
    
    return len(issues) == 0
