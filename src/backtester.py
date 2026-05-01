"""
Backtesting framework for trading strategies
"""
import pandas as pd
import numpy as np
from datetime import datetime

class BacktestEngine:
    """Backtest trading strategies"""
    
    def __init__(self, initial_balance=10000, commission=0.0001):
        """
        Initialize backtest engine
        
        Args:
            initial_balance: Starting capital
            commission: Trading commission (0.01%)
        """
        self.initial_balance = initial_balance
        self.commission = commission
    
    def run(self, data, signals, stop_loss=0.02, take_profit=0.03):
        """
        Run backtest
        
        Args:
            data: DataFrame with OHLCV data
            signals: Series with buy (1), sell (-1), hold (0) signals
            stop_loss: Stop loss percentage
            take_profit: Take profit percentage
            
        Returns:
            Dictionary with backtest results
        """
        balance = self.initial_balance
        position = 0
        entry_price = 0
        entry_date = None
        position_cost = 0  # actual cash spent on entry
        trades = []
        equity_curve = []
        
        for i, (idx, row) in enumerate(data.iterrows()):
            current_price = row['close']
            signal = signals.iloc[i] if i < len(signals) else 0
            
            # Check stop loss and take profit
            if position == 1:
                exit_price = None
                reason = None
                if current_price <= entry_price * (1 - stop_loss):
                    exit_price, reason = current_price, 'stop_loss'
                elif current_price >= entry_price * (1 + take_profit):
                    exit_price, reason = current_price, 'take_profit'
                
                if exit_price is not None:
                    proceeds = 100 * exit_price * (1 - self.commission)
                    pnl = (exit_price - entry_price) * 100 / entry_price
                    balance += proceeds
                    trades.append({'entry_date': entry_date, 'exit_date': idx,
                                   'entry_price': entry_price, 'exit_price': exit_price,
                                   'pnl_pct': pnl, 'reason': reason})
                    position = 0
            
            # Process signals
            if signal == 1 and position == 0:
                entry_price = current_price
                entry_date = idx
                position_cost = 100 * current_price * (1 + self.commission)
                balance -= position_cost
                position = 1
            elif signal == -1 and position == 1:
                proceeds = 100 * current_price * (1 - self.commission)
                pnl = (current_price - entry_price) * 100 / entry_price
                balance += proceeds
                trades.append({'entry_date': entry_date, 'exit_date': idx,
                               'entry_price': entry_price, 'exit_price': current_price,
                               'pnl_pct': pnl, 'reason': 'signal'})
                position = 0
            
            equity_curve.append(balance + (100 * current_price if position == 1 else 0))
        
        # Close open position at end
        if position == 1:
            final_price = data['close'].iloc[-1]
            proceeds = 100 * final_price * (1 - self.commission)
            pnl = (final_price - entry_price) * 100 / entry_price
            balance += proceeds
            trades.append({'entry_date': entry_date, 'exit_date': data.index[-1],
                           'entry_price': entry_price, 'exit_price': final_price,
                           'pnl_pct': pnl, 'reason': 'end'})
        
        # Calculate metrics
        equity_array = np.array(equity_curve)
        returns = np.diff(equity_array) / equity_array[:-1]
        
        total_return = (balance - self.initial_balance) / self.initial_balance
        annual_return = total_return / (len(data) / 252)  # Assuming daily data
        
        winning_trades = sum(1 for t in trades if t['pnl_pct'] > 0)
        losing_trades = sum(1 for t in trades if t['pnl_pct'] < 0)
        win_rate = winning_trades / len(trades) if trades else 0
        
        sharpe_ratio = np.mean(returns) / np.std(returns) * np.sqrt(252) if np.std(returns) > 0 else 0
        
        max_drawdown = self._calculate_max_drawdown(equity_array)
        
        results = {
            'initial_balance': self.initial_balance,
            'final_balance': balance,
            'total_return_pct': total_return * 100,
            'annual_return_pct': annual_return * 100,
            'total_trades': len(trades),
            'winning_trades': winning_trades,
            'losing_trades': losing_trades,
            'win_rate': win_rate * 100,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown_pct': max_drawdown * 100,
            'trades': pd.DataFrame(trades) if trades else pd.DataFrame()
        }
        
        return results
    
    @staticmethod
    def _calculate_max_drawdown(equity_curve):
        """Calculate maximum drawdown"""
        cummax = np.maximum.accumulate(equity_curve)
        drawdown = (equity_curve - cummax) / cummax
        return np.min(drawdown)


def generate_signals(df, use_ml=True, ml_predictor=None, X=None):
    """
    Generate trading signals
    
    Args:
        df: DataFrame with OHLCV and technical indicators
        use_ml: Use ML model predictions
        ml_predictor: Trained ML model
        X: Feature matrix from create_features (required when use_ml=True)
        
    Returns:
        Series with signals (1, -1, 0)
    """
    signals = pd.Series(0, index=df.index)
    
    # Technical analysis signals
    df = df.copy()
    
    # RSI signals
    rsi_buy = df['rsi_14'] < 30
    rsi_sell = df['rsi_14'] > 70
    
    # MACD signals
    macd_buy = (df['macd'] > df['macd_signal']) & (df['macd'].shift(1) <= df['macd_signal'].shift(1))
    macd_sell = (df['macd'] < df['macd_signal']) & (df['macd'].shift(1) >= df['macd_signal'].shift(1))
    
    # Moving average signals
    ma_buy = df['ema_12'] > df['ema_26']
    ma_sell = df['ema_12'] < df['ema_26']
    
    # Combine signals
    buy_signals = rsi_buy & macd_buy & ma_buy
    sell_signals = rsi_sell & macd_sell & ma_sell
    
    signals[buy_signals] = 1
    signals[sell_signals] = -1
    
    # Add ML signals if available
    if use_ml and ml_predictor is not None and X is not None:
        try:
            ml_proba = ml_predictor.predict_proba(X)
            signals.loc[X.index[ml_proba > 0.65]] = 1
            signals.loc[X.index[ml_proba < 0.35]] = -1
        except:
            pass
    
    return signals
