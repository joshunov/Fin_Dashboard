# Stock Analysis Dashboard

A comprehensive Python-based stock analysis and portfolio optimization dashboard using Streamlit.

## Features

### 📊 Stock Analysis Tab
- Real-time stock quotes and price data
- Interactive candlestick charts with volume
- Technical indicators:
  - Moving Averages (SMA 20, SMA 50)
  - RSI (Relative Strength Index)
  - MACD (Moving Average Convergence Divergence)
  - Bollinger Bands
- Performance metrics:
  - Total Return
  - Volatility (annualized)
  - Sharpe Ratio
  - Maximum Drawdown
  - **Alpha and Beta** (relative to benchmark)
- Cumulative returns visualization
- Historical data table

### 💼 Portfolio Optimization Tab
- Mean-variance portfolio optimization
- **Efficient Frontier** visualization
- Optimal portfolios:
  - Maximum Sharpe Ratio portfolio
  - Minimum Volatility portfolio
- Interactive charts:
  - Efficient frontier with random portfolios
  - Portfolio weight allocation (pie charts)
  - Asset correlation matrix
- Individual asset statistics
- Customizable parameters:
  - Number of stocks (2-10)
  - Historical period
  - Risk-free rate
  - Number of random portfolios for visualization

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Run the Dashboard

```bash
streamlit run dashboard.py
```

The dashboard will open in your browser at `http://localhost:8501`

### Stock Analysis

1. Enter a stock ticker symbol (e.g., AAPL, MSFT, GOOGL)
2. Select the time period for historical data
3. Optionally set a benchmark for alpha/beta calculation (default: SPY)
4. Click "Fetch Data" to load and analyze

### Portfolio Optimization

1. Navigate to the "Portfolio Optimization" tab
2. Enter 2-10 stock ticker symbols
3. Select the historical period for analysis
4. Set the risk-free rate (default: 2%)
5. Adjust the number of random portfolios for visualization
6. Click "Optimize Portfolio"

The tool will:
- Fetch historical data for all stocks
- Calculate the efficient frontier
- Find the maximum Sharpe ratio portfolio
- Find the minimum volatility portfolio
- Display correlation matrix
- Show optimal portfolio allocations

## Files

- **dashboard.py** - Main Streamlit dashboard application
- **stock_api.py** - Stock data fetching from Yahoo Finance
- **analysis_metrics.py** - Technical indicators and performance metrics calculation
- **portfolio_optimizer.py** - Mean-variance optimization and efficient frontier
- **requirements.txt** - Python dependencies

## Technical Details

### Analysis Metrics

- **Alpha**: Excess return relative to benchmark (annualized)
- **Beta**: Sensitivity to market movements
- **Sharpe Ratio**: Risk-adjusted return metric
- **Volatility**: Annualized standard deviation of returns
- **Maximum Drawdown**: Largest peak-to-trough decline

### Portfolio Optimization

Uses scipy.optimize to solve:
- **Max Sharpe Ratio**: Maximize (Return - Risk-Free Rate) / Volatility
- **Min Volatility**: Minimize portfolio variance subject to weights summing to 1
- **Efficient Frontier**: Set of optimal portfolios offering highest return for each risk level

## Data Source

Uses Yahoo Finance API (no API key required) via the yfinance-compatible endpoint.

## Notes

- Market data updates in real-time during market hours
- Historical data depends on availability from Yahoo Finance
- Portfolio optimization assumes normal distribution of returns
- Past performance does not guarantee future results
