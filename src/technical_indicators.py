"""
Technical indicators for forex analysis
"""
import pandas as pd
import numpy as np

class TechnicalIndicators:
    """Calculate technical indicators"""
    
    @staticmethod
    def sma(data, window=20):
        """Simple Moving Average"""
        return data.rolling(window=window).mean()
    
    @staticmethod
    def ema(data, window=20):
        """Exponential Moving Average"""
        return data.ewm(span=window, adjust=False).mean()
    
    @staticmethod
    def rsi(prices, period=14):
        """Relative Strength Index"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    @staticmethod
    def macd(prices, fast=12, slow=26, signal=9):
        """MACD - Moving Average Convergence Divergence"""
        ema_fast = prices.ewm(span=fast).mean()
        ema_slow = prices.ewm(span=slow).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal).mean()
        histogram = macd_line - signal_line
        return macd_line, signal_line, histogram
    
    @staticmethod
    def bollinger_bands(prices, period=20, std_dev=2):
        """Bollinger Bands"""
        sma = prices.rolling(window=period).mean()
        std = prices.rolling(window=period).std()
        upper = sma + (std * std_dev)
        lower = sma - (std * std_dev)
        return upper, sma, lower
    
    @staticmethod
    def atr(high, low, close, period=14):
        """Average True Range"""
        tr1 = high - low
        tr2 = abs(high - close.shift())
        tr3 = abs(low - close.shift())
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(window=period).mean()
        return atr
    
    @staticmethod
    def stochastic(high, low, close, period=14, smooth_k=3, smooth_d=3):
        """Stochastic Oscillator"""
        lowest_low = low.rolling(window=period).min()
        highest_high = high.rolling(window=period).max()
        k_percent = 100 * ((close - lowest_low) / (highest_high - lowest_low))
        k = k_percent.rolling(window=smooth_k).mean()
        d = k.rolling(window=smooth_d).mean()
        return k, d
    
    @staticmethod
    def add_all_indicators(df):
        """Add all technical indicators to dataframe"""
        df = df.copy()
        
        close = df['close']
        
        # Trend indicators
        df['sma_20'] = TechnicalIndicators.sma(close, 20)
        df['sma_50'] = TechnicalIndicators.sma(close, 50)
        df['ema_12'] = TechnicalIndicators.ema(close, 12)
        df['ema_26'] = TechnicalIndicators.ema(close, 26)
        
        # Momentum indicators
        df['rsi_14'] = TechnicalIndicators.rsi(close, 14)
        df['macd'], df['macd_signal'], df['macd_hist'] = TechnicalIndicators.macd(close)
        
        # Volatility indicators
        df['bb_upper'], df['bb_middle'], df['bb_lower'] = TechnicalIndicators.bollinger_bands(close)
        df['atr_14'] = TechnicalIndicators.atr(df['high'], df['low'], close)
        
        # Stochastic
        df['stoch_k'], df['stoch_d'] = TechnicalIndicators.stochastic(
            df['high'], df['low'], close
        )
        
        # Price changes
        df['returns'] = close.pct_change()
        df['log_returns'] = np.log(close / close.shift(1))
        
        return df


def create_features(df, lookback=20):
    """
    Create features for ML model
    
    Args:
        df: DataFrame with OHLCV and technical indicators
        lookback: Number of periods to look back
        
    Returns:
        Features DataFrame, Target Series
    """
    df = df.copy()
    
    # Normalize price
    df['price_norm'] = (df['close'] - df['close'].rolling(lookback).min()) / (
        df['close'].rolling(lookback).max() - df['close'].rolling(lookback).min()
    )
    
    # Target: 1 if price goes up next day, 0 otherwise
    df['target'] = (df['close'].shift(-1) > df['close']).astype(int)
    
    # Features: reshape recent data into features
    feature_cols = [
        'price_norm', 'returns', 'sma_20', 'sma_50', 'rsi_14', 
        'macd', 'atr_14', 'stoch_k', 'bb_upper', 'bb_lower'
    ]
    
    # Create lag features using concat to avoid fragmentation
    lag_frames = []
    for col in feature_cols:
        for lag in range(1, lookback + 1):
            s = df[col].shift(lag)
            s.name = f'{col}_lag_{lag}'
            lag_frames.append(s)
    df = pd.concat([df] + lag_frames, axis=1)

    feature_cols_expanded = [col for col in df.columns if 'lag_' in col]
    
    X = df[feature_cols_expanded].dropna()
    y = df.loc[X.index, 'target']
    
    return X, y
