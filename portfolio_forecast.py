"""
Portfolio Forecasting Module
Historical analysis and future projections with confidence intervals
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
from datetime import datetime, timedelta
import plotly.graph_objects as go
from plotly.subplots import make_subplots


class PortfolioForecaster:
    """Class for portfolio forecasting and projections"""
    
    def __init__(self, prices_df: pd.DataFrame, holdings: Dict[str, float]):
        """
        Initialize forecaster with historical prices and current holdings
        
        Args:
            prices_df: DataFrame with historical prices (columns = tickers)
            holdings: Dictionary mapping ticker to dollar amount invested
        """
        self.prices_df = prices_df
        self.holdings = holdings
        self.tickers = list(holdings.keys())
        
    def calculate_historical_returns(self, period_days: int = 252) -> Dict[str, Dict]:
        """
        Calculate historical returns and volatility for each stock
        
        Args:
            period_days: Number of days to calculate returns over
            
        Returns:
            Dictionary with mean return and volatility for each ticker
        """
        stats = {}
        
        for ticker in self.tickers:
            if ticker not in self.prices_df.columns:
                continue
                
            prices = self.prices_df[ticker].dropna()
            
            if len(prices) < 2:
                continue
            
            # Limit to specified period
            prices = prices.tail(min(period_days, len(prices)))
            
            # Calculate returns
            returns = prices.pct_change().dropna()
            
            # Annualized metrics
            mean_return = returns.mean() * 252
            volatility = returns.std() * np.sqrt(252)
            
            stats[ticker] = {
                'mean_return': mean_return,
                'volatility': volatility,
                'current_price': prices.iloc[-1],
                'start_price': prices.iloc[0]
            }
        
        return stats
    
    def forecast_stock(self, ticker: str, stats: Dict, forecast_years: int = 3,
                      num_simulations: int = 1000) -> pd.DataFrame:
        """
        Forecast individual stock using Monte Carlo simulation
        
        Args:
            ticker: Stock ticker symbol
            stats: Dictionary with mean_return and volatility
            forecast_years: Number of years to forecast
            num_simulations: Number of Monte Carlo simulations
            
        Returns:
            DataFrame with forecast dates and price projections
        """
        current_price = stats['current_price']
        mean_return = stats['mean_return']
        volatility = stats['volatility']
        
        # Trading days in forecast period
        forecast_days = forecast_years * 252
        
        # Generate Monte Carlo simulations
        dt = 1/252  # Daily time step
        simulations = np.zeros((forecast_days, num_simulations))
        
        for sim in range(num_simulations):
            prices = [current_price]
            for day in range(forecast_days):
                # Geometric Brownian Motion
                drift = (mean_return - 0.5 * volatility**2) * dt
                shock = volatility * np.sqrt(dt) * np.random.normal()
                price = prices[-1] * np.exp(drift + shock)
                prices.append(price)
            simulations[:, sim] = prices[1:]
        
        # Calculate percentiles
        median_forecast = np.median(simulations, axis=1)
        lower_bound = np.percentile(simulations, 5, axis=1)  # 5th percentile
        upper_bound = np.percentile(simulations, 95, axis=1)  # 95th percentile
        
        # Create date range
        last_date = self.prices_df.index[-1]
        forecast_dates = pd.date_range(
            start=last_date + timedelta(days=1),
            periods=forecast_days,
            freq='B'  # Business days
        )
        
        return pd.DataFrame({
            'Date': forecast_dates,
            'Median': median_forecast,
            'Lower_5': lower_bound,
            'Upper_95': upper_bound
        }).set_index('Date')
    
    def forecast_portfolio(self, forecast_years: int = 3, 
                          lookback_period: str = "1y",
                          num_simulations: int = 1000,
                          weights: np.ndarray = None) -> Dict:
        """
        Forecast entire portfolio value
        
        Args:
            forecast_years: Number of years to forecast
            lookback_period: Period for calculating historical returns ("1mo", "3mo", "1y", "5y")
            num_simulations: Number of Monte Carlo simulations
            weights: Optional custom weights for portfolio (must sum to 1)
            
        Returns:
            Dictionary with forecast data and portfolio statistics
        """
        # Convert lookback period to days
        period_map = {
            "1mo": 21,
            "3mo": 63,
            "6mo": 126,
            "1y": 252,
            "2y": 504,
            "5y": 1260
        }
        period_days = period_map.get(lookback_period, 252)
        
        # Calculate historical stats
        stats = self.calculate_historical_returns(period_days)
        
        # Forecast each stock
        forecasts = {}
        for ticker in self.tickers:
            if ticker in stats:
                forecasts[ticker] = self.forecast_stock(
                    ticker, stats[ticker], forecast_years, num_simulations
                )
        
        # Calculate current shares owned or use weights
        shares_owned = {}
        if weights is not None:
            # Use custom weights - allocate total investment according to weights
            total_invested = sum(self.holdings.values())
            for i, ticker in enumerate(self.tickers):
                if ticker in stats and i < len(weights):
                    allocation = total_invested * weights[i]
                    shares_owned[ticker] = allocation / stats[ticker]['current_price']
        else:
            # Use actual holdings
            for ticker in self.tickers:
                if ticker in stats:
                    shares_owned[ticker] = self.holdings[ticker] / stats[ticker]['current_price']
        
        # Calculate portfolio value over time
        if forecasts:
            # Get common date index
            all_dates = list(forecasts.values())[0].index
            
            # Initialize portfolio value arrays
            portfolio_median = np.zeros(len(all_dates))
            portfolio_lower = np.zeros(len(all_dates))
            portfolio_upper = np.zeros(len(all_dates))
            
            # Sum across all stocks
            for ticker, forecast in forecasts.items():
                if ticker in shares_owned:
                    shares = shares_owned[ticker]
                    portfolio_median += forecast['Median'].values * shares
                    portfolio_lower += forecast['Lower_5'].values * shares
                    portfolio_upper += forecast['Upper_95'].values * shares
            
            portfolio_forecast = pd.DataFrame({
                'Median': portfolio_median,
                'Lower_5': portfolio_lower,
                'Upper_95': portfolio_upper
            }, index=all_dates)
        else:
            portfolio_forecast = pd.DataFrame()
        
        return {
            'individual_forecasts': forecasts,
            'portfolio_forecast': portfolio_forecast,
            'stats': stats,
            'shares_owned': shares_owned,
            'total_invested': sum(self.holdings.values())
        }


def create_forecast_plot(historical_prices: pd.DataFrame,
                        forecast_data: pd.DataFrame,
                        ticker: str,
                        invested_amount: float) -> go.Figure:
    """
    Create interactive forecast plot with historical data and projections
    
    Args:
        historical_prices: Historical price data
        forecast_data: Forecast DataFrame with Median, Lower_5, Upper_95
        ticker: Stock ticker symbol
        invested_amount: Amount invested in this stock
        
    Returns:
        Plotly figure
    """
    fig = go.Figure()
    
    # Historical prices
    fig.add_trace(go.Scatter(
        x=historical_prices.index,
        y=historical_prices,
        name='Historical',
        line=dict(color='blue', width=2),
        hovertemplate='%{x}<br>Price: $%{y:.2f}<extra></extra>'
    ))
    
    # Median forecast
    fig.add_trace(go.Scatter(
        x=forecast_data.index,
        y=forecast_data['Median'],
        name='Forecast (Median)',
        line=dict(color='green', width=2, dash='dash'),
        hovertemplate='%{x}<br>Price: $%{y:.2f}<extra></extra>'
    ))
    
    # Confidence interval
    fig.add_trace(go.Scatter(
        x=forecast_data.index,
        y=forecast_data['Upper_95'],
        name='95th Percentile',
        line=dict(width=0),
        showlegend=False,
        hovertemplate='%{x}<br>Upper: $%{y:.2f}<extra></extra>'
    ))
    
    fig.add_trace(go.Scatter(
        x=forecast_data.index,
        y=forecast_data['Lower_5'],
        name='5th Percentile',
        fill='tonexty',
        fillcolor='rgba(0, 255, 0, 0.2)',
        line=dict(width=0),
        showlegend=True,
        hovertemplate='%{x}<br>Lower: $%{y:.2f}<extra></extra>'
    ))
    
    # Add vertical line at forecast start
    last_historical_date = historical_prices.index[-1]
    fig.add_vline(
        x=last_historical_date.timestamp() * 1000,  # Convert to milliseconds
        line_dash="dash",
        line_color="gray",
        annotation_text="Forecast Start",
        annotation_position="top"
    )
    
    fig.update_layout(
        title=f'{ticker} - Price Forecast (Invested: ${invested_amount:,.2f})',
        xaxis_title='Date',
        yaxis_title='Price ($)',
        hovermode='x unified',
        template='plotly_white',
        height=500
    )
    
    return fig


def create_portfolio_value_plot(historical_portfolio: pd.Series,
                               forecast_portfolio: pd.DataFrame,
                               total_invested: float) -> go.Figure:
    """
    Create portfolio value forecast plot
    
    Args:
        historical_portfolio: Historical portfolio value
        forecast_portfolio: Forecast DataFrame with Median, Lower_5, Upper_95
        total_invested: Total amount invested
        
    Returns:
        Plotly figure
    """
    fig = go.Figure()
    
    # Historical portfolio value
    fig.add_trace(go.Scatter(
        x=historical_portfolio.index,
        y=historical_portfolio,
        name='Historical Value',
        line=dict(color='blue', width=3),
        fill='tozeroy',
        fillcolor='rgba(0, 0, 255, 0.1)',
        hovertemplate='%{x}<br>Value: $%{y:,.2f}<extra></extra>'
    ))
    
    # Median forecast
    fig.add_trace(go.Scatter(
        x=forecast_portfolio.index,
        y=forecast_portfolio['Median'],
        name='Forecast (Median)',
        line=dict(color='green', width=3, dash='dash'),
        hovertemplate='%{x}<br>Value: $%{y:,.2f}<extra></extra>'
    ))
    
    # Confidence interval
    fig.add_trace(go.Scatter(
        x=forecast_portfolio.index,
        y=forecast_portfolio['Upper_95'],
        name='95th Percentile',
        line=dict(width=0),
        showlegend=False,
        hovertemplate='%{x}<br>Upper: $%{y:,.2f}<extra></extra>'
    ))
    
    fig.add_trace(go.Scatter(
        x=forecast_portfolio.index,
        y=forecast_portfolio['Lower_5'],
        name='5th Percentile',
        fill='tonexty',
        fillcolor='rgba(0, 255, 0, 0.3)',
        line=dict(width=0),
        showlegend=True,
        hovertemplate='%{x}<br>Lower: $%{y:,.2f}<extra></extra>'
    ))
    
    # Add horizontal line for initial investment
    fig.add_hline(
        y=total_invested,
        line_dash="dot",
        line_color="red",
        annotation_text=f"Initial Investment: ${total_invested:,.2f}",
        annotation_position="right"
    )
    
    # Add vertical line at forecast start
    last_historical_date = historical_portfolio.index[-1]
    fig.add_vline(
        x=last_historical_date.timestamp() * 1000,  # Convert to milliseconds
        line_dash="dash",
        line_color="gray",
        annotation_text="Forecast Start",
        annotation_position="top"
    )
    
    fig.update_layout(
        title='Total Portfolio Value - Historical & Forecast',
        xaxis_title='Date',
        yaxis_title='Portfolio Value ($)',
        hovermode='x unified',
        template='plotly_white',
        height=600
    )
    
    return fig


def create_comparison_plot(forecasts_dict: Dict[str, pd.DataFrame],
                          total_invested: float,
                          labels: Dict[str, str] = None) -> go.Figure:
    """
    Create comparison plot for multiple portfolio strategies
    
    Args:
        forecasts_dict: Dictionary mapping strategy name to forecast DataFrame
        total_invested: Total amount invested
        labels: Optional custom labels for strategies
        
    Returns:
        Plotly figure
    """
    fig = go.Figure()
    
    # Color scheme for different strategies
    colors = {
        'current': '#1f77b4',
        'equal': '#2ca02c',
        'max_sharpe': '#d62728',
        'min_vol': '#9467bd',
        'custom': '#ff7f0e'
    }
    
    if labels is None:
        labels = {}
    
    # Plot only the median line for each strategy (no confidence intervals)
    for strategy_name, forecast_df in forecasts_dict.items():
        if forecast_df.empty:
            continue
            
        color = colors.get(strategy_name, 'gray')
        label = labels.get(strategy_name, strategy_name.replace('_', ' ').title())
        
        # Median line only
        fig.add_trace(go.Scatter(
            x=forecast_df.index,
            y=forecast_df['Median'],
            name=label,
            line=dict(color=color, width=3),
            mode='lines',
            hovertemplate='%{x}<br>Value: $%{y:,.2f}<extra></extra>'
        ))
    
    # Add horizontal line for initial investment
    fig.add_hline(
        y=total_invested,
        line_dash="dot",
        line_color="rgba(128, 128, 128, 0.5)",
        line_width=2,
        annotation_text=f"Initial Investment: ${total_invested:,.2f}",
        annotation_position="bottom right"
    )
    
    fig.update_layout(
        title={
            'text': 'Portfolio Forecast Comparison - Expected Values',
            'x': 0.5,
            'xanchor': 'center',
            'font': {'size': 20}
        },
        xaxis_title='Date',
        yaxis_title='Portfolio Value ($)',
        hovermode='x unified',
        template='plotly_white',
        height=600,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="center",
            x=0.5,
            font=dict(size=12)
        ),
        font=dict(size=11)
    )
    
    return fig
