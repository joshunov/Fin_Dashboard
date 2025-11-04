"""
Stock Analysis Module
Calculates common financial metrics and technical indicators
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional


class StockAnalyzer:
    """Class to calculate stock analysis metrics"""
    
    def __init__(self, df: pd.DataFrame):
        """
        Initialize analyzer with historical data
        
        Args:
            df: DataFrame with OHLCV data (Open, High, Low, Close, Volume)
        """
        self.df = df.copy()
        
    def calculate_returns(self) -> pd.Series:
        """Calculate daily returns"""
        return self.df['Close'].pct_change()
    
    def calculate_cumulative_returns(self) -> pd.Series:
        """Calculate cumulative returns"""
        returns = self.calculate_returns()
        return (1 + returns).cumprod() - 1
    
    def calculate_moving_average(self, window: int = 20) -> pd.Series:
        """Calculate simple moving average"""
        return self.df['Close'].rolling(window=window).mean()
    
    def calculate_exponential_moving_average(self, span: int = 20) -> pd.Series:
        """Calculate exponential moving average"""
        return self.df['Close'].ewm(span=span, adjust=False).mean()
    
    def calculate_bollinger_bands(self, window: int = 20, num_std: float = 2) -> Dict[str, pd.Series]:
        """
        Calculate Bollinger Bands
        
        Returns:
            Dictionary with 'middle', 'upper', and 'lower' bands
        """
        middle = self.calculate_moving_average(window)
        std = self.df['Close'].rolling(window=window).std()
        
        return {
            'middle': middle,
            'upper': middle + (std * num_std),
            'lower': middle - (std * num_std)
        }
    
    def calculate_rsi(self, period: int = 14) -> pd.Series:
        """
        Calculate Relative Strength Index (RSI)
        
        Args:
            period: Look-back period (default: 14)
            
        Returns:
            Series with RSI values
        """
        delta = self.df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        
        return rsi
    
    def calculate_macd(self, fast: int = 12, slow: int = 26, signal: int = 9) -> Dict[str, pd.Series]:
        """
        Calculate MACD (Moving Average Convergence Divergence)
        
        Returns:
            Dictionary with 'macd', 'signal', and 'histogram'
        """
        exp1 = self.df['Close'].ewm(span=fast, adjust=False).mean()
        exp2 = self.df['Close'].ewm(span=slow, adjust=False).mean()
        
        macd = exp1 - exp2
        signal_line = macd.ewm(span=signal, adjust=False).mean()
        histogram = macd - signal_line
        
        return {
            'macd': macd,
            'signal': signal_line,
            'histogram': histogram
        }
    
    def calculate_volatility(self, window: int = 30) -> float:
        """
        Calculate annualized volatility
        
        Args:
            window: Number of days to calculate volatility over
            
        Returns:
            Annualized volatility as a percentage
        """
        returns = self.calculate_returns()
        volatility = returns.tail(window).std() * np.sqrt(252) * 100
        return round(volatility, 2)
    
    def calculate_sharpe_ratio(self, risk_free_rate: float = 0.02, window: int = 252) -> float:
        """
        Calculate Sharpe Ratio
        
        Args:
            risk_free_rate: Annual risk-free rate (default: 2%)
            window: Number of days to calculate over
            
        Returns:
            Sharpe ratio
        """
        returns = self.calculate_returns().tail(window)
        excess_returns = returns - (risk_free_rate / 252)
        
        if returns.std() == 0:
            return 0.0
        
        sharpe = np.sqrt(252) * excess_returns.mean() / returns.std()
        return round(sharpe, 2)
    
    def calculate_alpha_beta(self, market_returns: pd.Series, risk_free_rate: float = 0.02) -> Dict[str, float]:
        """
        Calculate alpha and beta relative to a market benchmark
        
        Args:
            market_returns: Series of market/benchmark returns
            risk_free_rate: Annual risk-free rate (default: 2%)
            
        Returns:
            Dictionary with 'alpha' and 'beta'
        """
        stock_returns = self.calculate_returns()
        
        # Align the data
        aligned_data = pd.DataFrame({
            'stock': stock_returns,
            'market': market_returns
        }).dropna()
        
        if len(aligned_data) < 2:
            return {'alpha': 0.0, 'beta': 1.0}
        
        # Calculate beta using covariance
        covariance = aligned_data['stock'].cov(aligned_data['market'])
        market_variance = aligned_data['market'].var()
        
        if market_variance == 0:
            beta = 1.0
        else:
            beta = covariance / market_variance
        
        # Calculate alpha (annualized)
        stock_mean_return = aligned_data['stock'].mean() * 252
        market_mean_return = aligned_data['market'].mean() * 252
        alpha = stock_mean_return - (risk_free_rate + beta * (market_mean_return - risk_free_rate))
        
        return {
            'alpha': round(alpha, 4),
            'beta': round(beta, 2)
        }
    
    def calculate_max_drawdown(self) -> Dict[str, float]:
        """
        Calculate maximum drawdown
        
        Returns:
            Dictionary with 'max_drawdown' and 'max_drawdown_pct'
        """
        cumulative = (1 + self.calculate_returns()).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        
        max_dd = drawdown.min()
        
        return {
            'max_drawdown': round(max_dd, 4),
            'max_drawdown_pct': round(max_dd * 100, 2)
        }
    
    def get_summary_statistics(self, market_returns: pd.Series = None) -> Dict:
        """
        Get comprehensive summary statistics
        
        Args:
            market_returns: Optional market/benchmark returns for alpha/beta calculation
            
        Returns:
            Dictionary with various metrics
        """
        returns = self.calculate_returns()
        
        current_price = self.df['Close'].iloc[-1]
        start_price = self.df['Close'].iloc[0]
        total_return = ((current_price - start_price) / start_price) * 100
        
        stats = {
            'current_price': round(current_price, 2),
            'period_start_price': round(start_price, 2),
            'period_high': round(self.df['High'].max(), 2),
            'period_low': round(self.df['Low'].min(), 2),
            'total_return_pct': round(total_return, 2),
            'avg_daily_return_pct': round(returns.mean() * 100, 3),
            'volatility_pct': self.calculate_volatility(),
            'sharpe_ratio': self.calculate_sharpe_ratio(),
            'max_drawdown_pct': self.calculate_max_drawdown()['max_drawdown_pct'],
            'avg_volume': int(self.df['Volume'].mean()),
            'total_trading_days': len(self.df)
        }
        
        # Calculate alpha and beta if market returns provided
        if market_returns is not None:
            alpha_beta = self.calculate_alpha_beta(market_returns)
            stats['alpha'] = alpha_beta['alpha']
            stats['beta'] = alpha_beta['beta']
        
        # Calculate RSI and MACD current values
        rsi = self.calculate_rsi()
        if not rsi.empty:
            stats['current_rsi'] = round(rsi.iloc[-1], 2)
        
        macd_data = self.calculate_macd()
        if not macd_data['macd'].empty:
            stats['current_macd'] = round(macd_data['macd'].iloc[-1], 2)
            stats['current_macd_signal'] = round(macd_data['signal'].iloc[-1], 2)
        
        return stats


def add_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add all technical indicators to the dataframe
    
    Args:
        df: DataFrame with OHLCV data
        
    Returns:
        DataFrame with added indicator columns
    """
    analyzer = StockAnalyzer(df)
    
    df = df.copy()
    df['Returns'] = analyzer.calculate_returns()
    df['Cumulative_Returns'] = analyzer.calculate_cumulative_returns()
    df['SMA_20'] = analyzer.calculate_moving_average(20)
    df['SMA_50'] = analyzer.calculate_moving_average(50)
    df['EMA_20'] = analyzer.calculate_exponential_moving_average(20)
    df['RSI'] = analyzer.calculate_rsi()
    
    bollinger = analyzer.calculate_bollinger_bands()
    df['BB_Middle'] = bollinger['middle']
    df['BB_Upper'] = bollinger['upper']
    df['BB_Lower'] = bollinger['lower']
    
    macd = analyzer.calculate_macd()
    df['MACD'] = macd['macd']
    df['MACD_Signal'] = macd['signal']
    df['MACD_Histogram'] = macd['histogram']
    
    return df
