"""
Stock Data API Module
Fetches live stock data from Yahoo Finance (free, no API key needed)
"""

import requests
import json
from datetime import datetime, timedelta
from typing import Dict, Optional, List
import pandas as pd


class StockDataAPI:
    """Class to fetch live stock data"""
    
    def __init__(self):
        self.base_url = "https://query1.finance.yahoo.com/v8/finance/chart/"
        
    def get_stock_quote(self, symbol: str) -> Optional[Dict]:
        """
        Get current stock quote for a given symbol
        
        Args:
            symbol: Stock ticker symbol (e.g., 'AAPL', 'MSFT', 'GOOGL')
            
        Returns:
            Dictionary with stock data or None if error
        """
        try:
            url = f"{self.base_url}{symbol}"
            params = {
                'interval': '1d',
                'range': '1d'
            }
            
            headers = {
                'User-Agent': 'Mozilla/5.0'
            }
            
            response = requests.get(url, params=params, headers=headers)
            response.raise_for_status()
            
            data = response.json()
            
            if 'chart' in data and 'result' in data['chart']:
                result = data['chart']['result'][0]
                meta = result['meta']
                
                stock_data = {
                    'symbol': symbol.upper(),
                    'currency': meta.get('currency', 'USD'),
                    'current_price': meta.get('regularMarketPrice'),
                    'previous_close': meta.get('previousClose'),
                    'open': meta.get('regularMarketOpen'),
                    'day_high': meta.get('regularMarketDayHigh'),
                    'day_low': meta.get('regularMarketDayLow'),
                    'volume': meta.get('regularMarketVolume'),
                    'timestamp': datetime.fromtimestamp(meta.get('regularMarketTime', 0)).isoformat(),
                    'timezone': meta.get('timezone', 'UTC')
                }
                
                # Calculate change
                if stock_data['current_price'] and stock_data['previous_close']:
                    change = stock_data['current_price'] - stock_data['previous_close']
                    change_percent = (change / stock_data['previous_close']) * 100
                    stock_data['change'] = round(change, 2)
                    stock_data['change_percent'] = round(change_percent, 2)
                
                return stock_data
            else:
                print(f"Error: No data found for symbol {symbol}")
                return None
                
        except requests.exceptions.RequestException as e:
            print(f"Error fetching data for {symbol}: {e}")
            return None
        except Exception as e:
            print(f"Unexpected error: {e}")
            return None
    
    def get_multiple_quotes(self, symbols: List[str]) -> Dict[str, Optional[Dict]]:
        """
        Get quotes for multiple stock symbols
        
        Args:
            symbols: List of stock ticker symbols
            
        Returns:
            Dictionary mapping symbols to their stock data
        """
        results = {}
        for symbol in symbols:
            results[symbol] = self.get_stock_quote(symbol)
        return results
    
    def get_historical_data(self, symbol: str, period: str = "1y") -> Optional[pd.DataFrame]:
        """
        Get historical stock data
        
        Args:
            symbol: Stock ticker symbol
            period: Time period - "1d", "5d", "1mo", "3mo", "6mo", "1y", "2y", "5y", "10y", "ytd", "max"
            
        Returns:
            DataFrame with columns: Date, Open, High, Low, Close, Volume
        """
        try:
            url = f"{self.base_url}{symbol}"
            params = {
                'interval': '1d',
                'range': period
            }
            
            headers = {
                'User-Agent': 'Mozilla/5.0'
            }
            
            response = requests.get(url, params=params, headers=headers)
            response.raise_for_status()
            
            data = response.json()
            
            if 'chart' in data and 'result' in data['chart']:
                result = data['chart']['result'][0]
                
                timestamps = result['timestamp']
                quotes = result['indicators']['quote'][0]
                
                df = pd.DataFrame({
                    'Date': [datetime.fromtimestamp(ts) for ts in timestamps],
                    'Open': quotes['open'],
                    'High': quotes['high'],
                    'Low': quotes['low'],
                    'Close': quotes['close'],
                    'Volume': quotes['volume']
                })
                
                df['Date'] = pd.to_datetime(df['Date'])
                df.set_index('Date', inplace=True)
                
                # Remove rows with all NaN values
                df = df.dropna(how='all')
                
                return df
            else:
                print(f"Error: No historical data found for symbol {symbol}")
                return None
                
        except requests.exceptions.RequestException as e:
            print(f"Error fetching historical data for {symbol}: {e}")
            return None
        except Exception as e:
            print(f"Unexpected error: {e}")
            return None
    
    def format_quote(self, stock_data: Dict) -> str:
        """
        Format stock data for display
        
        Args:
            stock_data: Dictionary containing stock information
            
        Returns:
            Formatted string
        """
        if not stock_data:
            return "No data available"
        
        change_symbol = "+" if stock_data.get('change', 0) >= 0 else ""
        
        # Helper function to format values, handling None
        def fmt(value, decimals=2):
            if value is None:
                return "N/A"
            return f"{value:.{decimals}f}"
        
        output = f"""
Symbol: {stock_data['symbol']}
Price: {stock_data['currency']} {fmt(stock_data.get('current_price'))}
Change: {change_symbol}{fmt(stock_data.get('change'))} ({change_symbol}{fmt(stock_data.get('change_percent'))}%)
Open: {fmt(stock_data.get('open'))}
High: {fmt(stock_data.get('day_high'))}
Low: {fmt(stock_data.get('day_low'))}
Volume: {stock_data.get('volume', 0):,}
Previous Close: {fmt(stock_data.get('previous_close'))}
Last Updated: {stock_data.get('timestamp', 'N/A')}
"""
        return output.strip()


def get_stock_data(symbols: List[str] = None) -> Dict:
    """
    Main function to fetch stock data
    
    Args:
        symbols: List of stock ticker symbols (default: ["AAPL", "MSFT", "GOOGL", "TSLA"])
        
    Returns:
        Dictionary containing stock data for all requested symbols
    """
    if symbols is None:
        symbols = ["AAPL", "MSFT", "GOOGL", "TSLA"]
    
    api = StockDataAPI()
    
    if len(symbols) == 1:
        # Return single stock data
        return api.get_stock_quote(symbols[0])
    else:
        # Return multiple stocks data
        return api.get_multiple_quotes(symbols)


def main():
    """Example usage demonstrating the get_stock_data function"""
    
    # Example 1: Get single stock quote
    print("=== Single Stock Quote ===")
    stock = get_stock_data(["AAPL"])
    if stock:
        api = StockDataAPI()
        print(api.format_quote(stock))
    
    print("\n" + "="*50 + "\n")
    
    # Example 2: Get multiple stock quotes (using default symbols)
    print("=== Multiple Stock Quotes ===")
    quotes = get_stock_data()
    
    for symbol, data in quotes.items():
        if data:
            current = data.get('current_price')
            change_pct = data.get('change_percent', 0)
            if current is not None:
                print(f"{symbol}: ${current:.2f} ({change_pct:+.2f}%)")
            else:
                print(f"{symbol}: Data unavailable")
    
    print("\n" + "="*50 + "\n")
    
    # Example 3: Get data as JSON
    print("=== JSON Output ===")
    stock = get_stock_data(["MSFT"])
    if stock:
        print(json.dumps(stock, indent=2))


if __name__ == "__main__":
    main()
