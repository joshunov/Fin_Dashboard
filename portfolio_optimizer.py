"""
Portfolio Optimization Module
Mean-variance optimization and efficient frontier calculation
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Tuple
from scipy.optimize import minimize
import plotly.graph_objects as go


class PortfolioOptimizer:
    """Class for portfolio optimization using mean-variance analysis"""
    
    def __init__(self, returns_data: pd.DataFrame):
        """
        Initialize optimizer with historical returns
        
        Args:
            returns_data: DataFrame with returns for each asset (columns = tickers)
        """
        self.returns = returns_data
        self.mean_returns = returns_data.mean() * 252  # Annualized
        self.cov_matrix = returns_data.cov() * 252  # Annualized
        self.num_assets = len(returns_data.columns)
        
    def portfolio_performance(self, weights: np.ndarray) -> Tuple[float, float]:
        """
        Calculate portfolio return and volatility
        
        Args:
            weights: Array of portfolio weights
            
        Returns:
            Tuple of (returns, volatility)
        """
        returns = np.sum(self.mean_returns * weights)
        volatility = np.sqrt(np.dot(weights.T, np.dot(self.cov_matrix, weights)))
        return returns, volatility
    
    def negative_sharpe_ratio(self, weights: np.ndarray, risk_free_rate: float = 0.02) -> float:
        """
        Calculate negative Sharpe ratio (for minimization)
        
        Args:
            weights: Array of portfolio weights
            risk_free_rate: Annual risk-free rate
            
        Returns:
            Negative Sharpe ratio
        """
        returns, volatility = self.portfolio_performance(weights)
        return -(returns - risk_free_rate) / volatility
    
    def portfolio_volatility(self, weights: np.ndarray) -> float:
        """Calculate portfolio volatility"""
        return self.portfolio_performance(weights)[1]
    
    def optimize_max_sharpe(self, risk_free_rate: float = 0.02) -> Dict:
        """
        Find portfolio with maximum Sharpe ratio
        
        Args:
            risk_free_rate: Annual risk-free rate
            
        Returns:
            Dictionary with optimal weights, return, volatility, and Sharpe ratio
        """
        constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
        bounds = tuple((0, 1) for _ in range(self.num_assets))
        initial_guess = np.array([1/self.num_assets] * self.num_assets)
        
        result = minimize(
            self.negative_sharpe_ratio,
            initial_guess,
            args=(risk_free_rate,),
            method='SLSQP',
            bounds=bounds,
            constraints=constraints
        )
        
        weights = result.x
        ret, vol = self.portfolio_performance(weights)
        sharpe = (ret - risk_free_rate) / vol
        
        return {
            'weights': weights,
            'return': ret,
            'volatility': vol,
            'sharpe_ratio': sharpe
        }
    
    def optimize_min_volatility(self) -> Dict:
        """
        Find portfolio with minimum volatility
        
        Returns:
            Dictionary with optimal weights, return, and volatility
        """
        constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
        bounds = tuple((0, 1) for _ in range(self.num_assets))
        initial_guess = np.array([1/self.num_assets] * self.num_assets)
        
        result = minimize(
            self.portfolio_volatility,
            initial_guess,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints
        )
        
        weights = result.x
        ret, vol = self.portfolio_performance(weights)
        
        return {
            'weights': weights,
            'return': ret,
            'volatility': vol
        }
    
    def efficient_frontier(self, num_portfolios: int = 50) -> pd.DataFrame:
        """
        Calculate efficient frontier
        
        Args:
            num_portfolios: Number of portfolios to generate
            
        Returns:
            DataFrame with returns, volatility, and Sharpe ratio for each portfolio
        """
        min_vol_port = self.optimize_min_volatility()
        max_sharpe_port = self.optimize_max_sharpe()
        
        # Target returns range
        min_return = min_vol_port['return']
        max_return = max(self.mean_returns)
        target_returns = np.linspace(min_return, max_return, num_portfolios)
        
        frontier_volatility = []
        frontier_returns = []
        frontier_weights = []
        
        for target in target_returns:
            constraints = (
                {'type': 'eq', 'fun': lambda x: np.sum(x) - 1},
                {'type': 'eq', 'fun': lambda x: self.portfolio_performance(x)[0] - target}
            )
            bounds = tuple((0, 1) for _ in range(self.num_assets))
            initial_guess = np.array([1/self.num_assets] * self.num_assets)
            
            result = minimize(
                self.portfolio_volatility,
                initial_guess,
                method='SLSQP',
                bounds=bounds,
                constraints=constraints,
                options={'maxiter': 1000}
            )
            
            if result.success:
                weights = result.x
                ret, vol = self.portfolio_performance(weights)
                frontier_returns.append(ret)
                frontier_volatility.append(vol)
                frontier_weights.append(weights)
        
        return pd.DataFrame({
            'Return': frontier_returns,
            'Volatility': frontier_volatility,
            'Sharpe': [(r - 0.02) / v for r, v in zip(frontier_returns, frontier_volatility)]
        })
    
    def generate_random_portfolios(self, num_portfolios: int = 5000, 
                                   risk_free_rate: float = 0.02) -> pd.DataFrame:
        """
        Generate random portfolios for visualization
        
        Args:
            num_portfolios: Number of random portfolios to generate
            risk_free_rate: Annual risk-free rate
            
        Returns:
            DataFrame with portfolio metrics
        """
        results = np.zeros((3, num_portfolios))
        
        for i in range(num_portfolios):
            weights = np.random.random(self.num_assets)
            weights /= np.sum(weights)
            
            ret, vol = self.portfolio_performance(weights)
            sharpe = (ret - risk_free_rate) / vol
            
            results[0, i] = ret
            results[1, i] = vol
            results[2, i] = sharpe
        
        return pd.DataFrame({
            'Return': results[0],
            'Volatility': results[1],
            'Sharpe': results[2]
        })


def create_efficient_frontier_plot(
    optimizer: PortfolioOptimizer,
    tickers: List[str],
    random_portfolios: pd.DataFrame = None
) -> go.Figure:
    """
    Create interactive efficient frontier plot
    
    Args:
        optimizer: PortfolioOptimizer instance
        tickers: List of ticker symbols
        random_portfolios: Optional DataFrame of random portfolios
        
    Returns:
        Plotly figure
    """
    fig = go.Figure()
    
    # Add random portfolios if provided
    if random_portfolios is not None:
        fig.add_trace(go.Scatter(
            x=random_portfolios['Volatility'],
            y=random_portfolios['Return'],
            mode='markers',
            marker=dict(
                size=5,
                color=random_portfolios['Sharpe'],
                colorscale='Viridis',
                showscale=True,
                colorbar=dict(title="Sharpe<br>Ratio"),
                line=dict(width=0)
            ),
            name='Random Portfolios',
            hovertemplate='Volatility: %{x:.2%}<br>Return: %{y:.2%}<extra></extra>'
        ))
    
    # Calculate and add efficient frontier
    frontier = optimizer.efficient_frontier(num_portfolios=100)
    fig.add_trace(go.Scatter(
        x=frontier['Volatility'],
        y=frontier['Return'],
        mode='lines',
        line=dict(color='red', width=3),
        name='Efficient Frontier',
        hovertemplate='Volatility: %{x:.2%}<br>Return: %{y:.2%}<extra></extra>'
    ))
    
    # Add max Sharpe ratio portfolio
    max_sharpe = optimizer.optimize_max_sharpe()
    fig.add_trace(go.Scatter(
        x=[max_sharpe['volatility']],
        y=[max_sharpe['return']],
        mode='markers',
        marker=dict(color='green', size=15, symbol='star'),
        name='Max Sharpe Ratio',
        hovertemplate='Volatility: %{x:.2%}<br>Return: %{y:.2%}<br>Sharpe: ' + 
                     f"{max_sharpe['sharpe_ratio']:.2f}<extra></extra>"
    ))
    
    # Add min volatility portfolio
    min_vol = optimizer.optimize_min_volatility()
    fig.add_trace(go.Scatter(
        x=[min_vol['volatility']],
        y=[min_vol['return']],
        mode='markers',
        marker=dict(color='blue', size=15, symbol='diamond'),
        name='Min Volatility',
        hovertemplate='Volatility: %{x:.2%}<br>Return: %{y:.2%}<extra></extra>'
    ))
    
    # Add individual assets
    for i, ticker in enumerate(tickers):
        asset_return = optimizer.mean_returns[i]
        asset_vol = np.sqrt(optimizer.cov_matrix.iloc[i, i])
        
        fig.add_trace(go.Scatter(
            x=[asset_vol],
            y=[asset_return],
            mode='markers+text',
            marker=dict(color='orange', size=12, symbol='square'),
            text=[ticker],
            textposition='top center',
            name=ticker,
            hovertemplate=f'{ticker}<br>Volatility: %{{x:.2%}}<br>Return: %{{y:.2%}}<extra></extra>'
        ))
    
    fig.update_layout(
        title='Efficient Frontier with Random Portfolios',
        xaxis_title='Volatility (Annual)',
        yaxis_title='Expected Return (Annual)',
        hovermode='closest',
        template='plotly_white',
        height=600,
        xaxis=dict(tickformat='.1%'),
        yaxis=dict(tickformat='.1%')
    )
    
    return fig


def create_weights_chart(weights: np.ndarray, tickers: List[str], title: str) -> go.Figure:
    """
    Create pie chart for portfolio weights
    
    Args:
        weights: Array of portfolio weights
        tickers: List of ticker symbols
        title: Chart title
        
    Returns:
        Plotly figure
    """
    fig = go.Figure(data=[go.Pie(
        labels=tickers,
        values=weights,
        hole=0.3,
        hovertemplate='%{label}<br>Weight: %{value:.1%}<extra></extra>'
    )])
    
    fig.update_layout(
        title=title,
        template='plotly_white',
        height=400
    )
    
    return fig
