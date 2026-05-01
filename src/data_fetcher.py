"""
Fetch forex data from various sources
"""
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
import numpy as np

class ForexDataFetcher:
    """Fetch and preprocess forex data"""
    
    # Common forex pairs
    PAIRS = {
        'EURUSD': 'EURUSD=X',
        'GBPUSD': 'GBPUSD=X',
        'USDJPY': 'USDJPY=X',
        'USDCHF': 'USDCHF=X',
        'AUDUSD': 'AUDUSD=X',
        'NZDUSD': 'NZDUSD=X',
        'USDCAD': 'USDCAD=X',
    }
    
    def __init__(self):
        """Initialize fetcher"""
        pass
    
    def fetch(self, pair='EURUSD', start_date=None, end_date=None, interval='1d'):
        """
        Fetch forex data
        
        Args:
            pair: Forex pair (e.g., 'EURUSD')
            start_date: Start date (default: 5 years ago)
            end_date: End date (default: today)
            interval: Time interval ('1d', '1h', '15m', etc.)
            
        Returns:
            DataFrame with OHLCV data
        """
        if pair not in self.PAIRS:
            raise ValueError(f"Pair {pair} not supported. Choose from {list(self.PAIRS.keys())}")
        
        if start_date is None:
            start_date = (datetime.now() - timedelta(days=5*365)).strftime('%Y-%m-%d')
        if end_date is None:
            end_date = datetime.now().strftime('%Y-%m-%d')
        
        print(f"Fetching {pair} data from {start_date} to {end_date}...")
        
        data = yf.download(
            self.PAIRS[pair],
            start=start_date,
            end=end_date,
            interval=interval,
            progress=False
        )
        
        # Clean column names (handle MultiIndex from newer yfinance versions)
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = [col[0].lower() for col in data.columns]
        else:
            data.columns = [col.lower() for col in data.columns]
        
        if data.empty:
            raise ValueError(f"No data found for {pair}")
        
        print(f"Fetched {len(data)} rows")
        return data
    
    def save(self, data, filepath):
        """Save data to CSV"""
        data.to_csv(filepath)
        print(f"Saved to {filepath}")
    
    def load(self, filepath):
        """Load data from CSV"""
        data = pd.read_csv(filepath, index_col=0, parse_dates=True)
        return data


def get_forex_data(pair='EURUSD', use_cache=True, cache_path='data/'):
    """
    Convenient function to get forex data
    
    Args:
        pair: Forex pair
        use_cache: Use cached data if available
        cache_path: Path to cache directory
        
    Returns:
        DataFrame with OHLCV data
    """
    import os
    
    cache_file = f"{cache_path}{pair.lower()}_daily.csv"
    
    if use_cache and os.path.exists(cache_file):
        print(f"Loading cached data from {cache_file}")
        fetcher = ForexDataFetcher()
        return fetcher.load(cache_file)
    
    fetcher = ForexDataFetcher()
    data = fetcher.fetch(pair)
    os.makedirs(cache_path, exist_ok=True)
    fetcher.save(data, cache_file)
    return data
