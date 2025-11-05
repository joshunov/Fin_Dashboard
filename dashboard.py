"""
Stock Dashboard Application
Interactive dashboard for stock analysis with visualizations
"""

import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
from datetime import datetime
import numpy as np

from stock_api import StockDataAPI, get_stock_data
from analysis_metrics import StockAnalyzer, add_all_indicators
from portfolio_optimizer import PortfolioOptimizer, create_efficient_frontier_plot, create_weights_chart
from portfolio_forecast import PortfolioForecaster, create_forecast_plot, create_portfolio_value_plot, create_comparison_plot


# Page configuration
st.set_page_config(
    page_title="Stock Analysis Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 0rem 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    </style>
""", unsafe_allow_html=True)


def create_price_chart(df: pd.DataFrame, symbol: str) -> go.Figure:
    """Create interactive price chart with volume"""
    
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        subplot_titles=(f'{symbol} Price History', 'Volume'),
        row_heights=[0.7, 0.3]
    )
    
    # Candlestick chart
    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df['Open'],
            high=df['High'],
            low=df['Low'],
            close=df['Close'],
            name='Price'
        ),
        row=1, col=1
    )
    
    # Add moving averages if available
    if 'SMA_20' in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df['SMA_20'],
                name='SMA 20',
                line=dict(color='orange', width=1)
            ),
            row=1, col=1
        )
    
    if 'SMA_50' in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df['SMA_50'],
                name='SMA 50',
                line=dict(color='blue', width=1)
            ),
            row=1, col=1
        )
    
    # Volume bars
    colors = ['red' if df['Close'].iloc[i] < df['Open'].iloc[i] else 'green' 
              for i in range(len(df))]
    
    fig.add_trace(
        go.Bar(
            x=df.index,
            y=df['Volume'],
            name='Volume',
            marker_color=colors,
            showlegend=False
        ),
        row=2, col=1
    )
    
    fig.update_layout(
        height=700,
        xaxis_rangeslider_visible=False,
        hovermode='x unified',
        template='plotly_white'
    )
    
    fig.update_xaxes(title_text="Date", row=2, col=1)
    fig.update_yaxes(title_text="Price ($)", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)
    
    return fig


def create_rsi_chart(df: pd.DataFrame) -> go.Figure:
    """Create RSI chart"""
    
    fig = go.Figure()
    
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df['RSI'],
            name='RSI',
            line=dict(color='purple', width=2)
        )
    )
    
    # Add overbought/oversold lines
    fig.add_hline(y=70, line_dash="dash", line_color="red", annotation_text="Overbought")
    fig.add_hline(y=30, line_dash="dash", line_color="green", annotation_text="Oversold")
    
    fig.update_layout(
        title='Relative Strength Index (RSI)',
        height=300,
        xaxis_title='Date',
        yaxis_title='RSI',
        template='plotly_white',
        hovermode='x unified'
    )
    
    return fig


def create_macd_chart(df: pd.DataFrame) -> go.Figure:
    """Create MACD chart"""
    
    fig = go.Figure()
    
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df['MACD'],
            name='MACD',
            line=dict(color='blue', width=2)
        )
    )
    
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df['MACD_Signal'],
            name='Signal',
            line=dict(color='red', width=2)
        )
    )
    
    # Histogram
    colors = ['green' if val >= 0 else 'red' for val in df['MACD_Histogram']]
    fig.add_trace(
        go.Bar(
            x=df.index,
            y=df['MACD_Histogram'],
            name='Histogram',
            marker_color=colors
        )
    )
    
    fig.update_layout(
        title='MACD (Moving Average Convergence Divergence)',
        height=300,
        xaxis_title='Date',
        yaxis_title='MACD',
        template='plotly_white',
        hovermode='x unified'
    )
    
    return fig


def create_returns_chart(df: pd.DataFrame) -> go.Figure:
    """Create cumulative returns chart"""
    
    fig = go.Figure()
    
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df['Cumulative_Returns'] * 100,
            name='Cumulative Returns',
            fill='tozeroy',
            line=dict(color='green', width=2)
        )
    )
    
    fig.update_layout(
        title='Cumulative Returns (%)',
        height=300,
        xaxis_title='Date',
        yaxis_title='Returns (%)',
        template='plotly_white',
        hovermode='x unified'
    )
    
    return fig


def main():
    """Main dashboard application"""
    
    st.title("📈 Stock Analysis Dashboard")
    
    # Create tabs
    tab1, tab2, tab3 = st.tabs(["📊 Stock Analysis", "🔮 Portfolio Forecast", "💼 Portfolio Optimisation"])
    
    with tab1:
        stock_analysis_tab()
    
    with tab2:
        portfolio_forecast_tab()
    
    with tab3:
        portfolio_optimisation_tab()


def stock_analysis_tab():
    """Stock analysis tab content"""
    
    st.markdown("---")
    
    # Main content area for inputs
    st.subheader("⚙️ Stock Selection")
    
    col1, col2, col3 = st.columns([2, 2, 1])
    
    with col1:
        symbol = st.text_input(
            "Stock Ticker Symbol",
            value="AAPL",
            help="Enter a valid stock ticker symbol (e.g., AAPL, MSFT, GOOGL)"
        ).upper()
    
    with col2:
        # Time period selection
        period_options = {
            "1 Month": "1mo",
            "3 Months": "3mo",
            "6 Months": "6mo",
            "1 Year": "1y",
            "2 Years": "2y",
            "5 Years": "5y",
            "Max": "max"
        }
        
        period_label = st.selectbox(
            "Time Period",
            options=list(period_options.keys()),
            index=3  # Default to 1 Year
        )
        period = period_options[period_label]
    
    with col3:
        # Benchmark selection for alpha/beta
        benchmark = st.text_input(
            "Benchmark",
            value="SPY",
            help="Benchmark ticker (e.g., SPY for S&P 500)"
        ).upper()
    
    # Fetch data button
    fetch_button = st.button("🔄 Fetch Data", use_container_width=True, type="primary")
    
    st.markdown("---")
    
    # Main content
    if fetch_button or 'current_symbol' not in st.session_state:
        st.session_state.current_symbol = symbol
        st.session_state.current_period = period
        st.session_state.current_benchmark = benchmark
        
        with st.spinner(f"Fetching data for {symbol}..."):
            # Get current quote
            api = StockDataAPI()
            quote = api.get_stock_quote(symbol)
            
            # Get historical data
            hist_data = api.get_historical_data(symbol, period)
            
            # Get benchmark data
            benchmark_data = api.get_historical_data(benchmark, period)
            
            if quote is None or hist_data is None:
                st.error(f"❌ Could not fetch data for {symbol}. Please check the ticker symbol and try again.")
                return
            
            st.session_state.quote = quote
            st.session_state.hist_data = hist_data
            st.session_state.benchmark_data = benchmark_data
    
    # Display data if available
    if 'quote' in st.session_state and 'hist_data' in st.session_state:
        quote = st.session_state.quote
        hist_data = st.session_state.hist_data
        symbol = st.session_state.current_symbol
        
        # Header with current price
        col1, col2, col3, col4 = st.columns([2, 1, 1, 1])
        
        # Helper function to format values safely
        def safe_format(value, default=0.0):
            return f"${value:.2f}" if value is not None else f"${default:.2f}"
        
        with col1:
            current = quote.get('current_price')
            change = quote.get('change', 0)
            change_pct = quote.get('change_percent', 0)
            
            st.metric(
                label=f"{symbol}",
                value=safe_format(current),
                delta=f"{change:.2f} ({change_pct:.2f}%)" if change is not None else "N/A"
            )
        
        with col2:
            st.metric(label="Open", value=safe_format(quote.get('open')))
        
        with col3:
            st.metric(label="High", value=safe_format(quote.get('day_high')))
        
        with col4:
            st.metric(label="Low", value=safe_format(quote.get('day_low')))
        
        st.markdown("---")
        
        # Add indicators to historical data
        df_with_indicators = add_all_indicators(hist_data)
        
        # Create analyzer for statistics
        analyzer = StockAnalyzer(hist_data)
        
        # Calculate alpha/beta if benchmark data available
        market_returns = None
        if 'benchmark_data' in st.session_state and st.session_state.benchmark_data is not None:
            market_returns = st.session_state.benchmark_data['Close'].pct_change()
        
        stats = analyzer.get_summary_statistics(market_returns)
        
        # Statistics section
        st.subheader("📊 Performance Metrics")
        
        col1, col2, col3, col4, col5, col6 = st.columns(6)
        
        with col1:
            st.metric("Total Return", f"{stats['total_return_pct']:.2f}%")
        
        with col2:
            st.metric("Volatility", f"{stats['volatility_pct']:.2f}%")
        
        with col3:
            st.metric("Sharpe Ratio", f"{stats['sharpe_ratio']:.2f}")
        
        with col4:
            st.metric("Max Drawdown", f"{stats['max_drawdown_pct']:.2f}%")
        
        with col5:
            if 'current_rsi' in stats:
                st.metric("RSI", f"{stats['current_rsi']:.2f}")
        
        with col6:
            if 'alpha' in stats:
                st.metric("Alpha", f"{stats['alpha']:.4f}")
        
        # Second row for Beta
        if 'beta' in stats:
            col1, col2, col3, col4, col5, col6 = st.columns(6)
            with col1:
                st.metric("Beta", f"{stats['beta']:.2f}")
        
        st.markdown("---")
        
        # Price chart
        st.subheader("💹 Price & Volume")
        price_chart = create_price_chart(df_with_indicators, symbol)
        st.plotly_chart(price_chart, use_container_width=True)
        
        # Technical indicators
        st.subheader("📉 Technical Indicators")
        
        col1, col2 = st.columns(2)
        
        with col1:
            rsi_chart = create_rsi_chart(df_with_indicators)
            st.plotly_chart(rsi_chart, use_container_width=True)
        
        with col2:
            macd_chart = create_macd_chart(df_with_indicators)
            st.plotly_chart(macd_chart, use_container_width=True)
        
        # Returns chart
        returns_chart = create_returns_chart(df_with_indicators)
        st.plotly_chart(returns_chart, use_container_width=True)
        
        # Data table
        with st.expander("📋 View Raw Data"):
            st.dataframe(
                df_with_indicators.tail(100).sort_index(ascending=False),
                use_container_width=True
            )
        
        # Additional statistics
        with st.expander("📈 Detailed Statistics"):
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**Price Statistics**")
                st.write(f"- Period Start: ${stats['period_start_price']:.2f}")
                st.write(f"- Period High: ${stats['period_high']:.2f}")
                st.write(f"- Period Low: ${stats['period_low']:.2f}")
                st.write(f"- Current Price: ${stats['current_price']:.2f}")
            
            with col2:
                st.write("**Performance Metrics**")
                st.write(f"- Avg Daily Return: {stats['avg_daily_return_pct']:.3f}%")
                st.write(f"- Trading Days: {stats['total_trading_days']}")
                st.write(f"- Avg Volume: {stats['avg_volume']:,}")
                if 'current_macd' in stats:
                    st.write(f"- MACD: {stats['current_macd']:.2f}")


def portfolio_forecast_tab():
    """Portfolio forecast tab content"""
    
    st.markdown("---")
    
    # Main content area for inputs
    st.subheader("⚙️ Portfolio Setup")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        # Number of stocks
        num_stocks = st.number_input(
            "Number of Stocks",
            min_value=1,
            max_value=10,
            value=3,
            step=1,
            key="forecast_num_stocks"
        )
    
    with col2:
        # Historical period for calculating growth rates
        lookback_options = {
            "1 Month": "1mo",
            "3 Months": "3mo",
            "6 Months": "6mo",
            "1 Year": "1y",
            "2 Years": "2y",
            "5 Years": "5y"
        }
        
        lookback_label = st.selectbox(
            "Historical Period for Growth Rate",
            options=list(lookback_options.keys()),
            index=3,  # Default to 1 Year
            key="forecast_lookback"
        )
        lookback_period = lookback_options[lookback_label]
    
    # Input tickers and amounts
    st.markdown("### Enter Your Holdings")
    holdings = {}
    tickers = []
    
    # Create columns for stock inputs
    cols_per_row = 2
    for i in range(num_stocks):
        if i % cols_per_row == 0:
            cols = st.columns(cols_per_row)
        
        with cols[i % cols_per_row]:
            with st.container():
                st.markdown(f"**Stock {i+1}**")
                ticker = st.text_input(
                    "Ticker",
                    value=["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA", "NVDA", "JPM", "META", "NFLX", "DIS"][i] if i < 10 else "",
                    key=f"forecast_ticker_{i}",
                    label_visibility="collapsed"
                ).upper()
                
                amount = st.number_input(
                    "Amount ($)",
                    min_value=0.0,
                    value=10000.0,
                    step=100.0,
                    key=f"forecast_amount_{i}",
                    label_visibility="collapsed"
                )
                
                if ticker and amount > 0:
                    holdings[ticker] = amount
                    tickers.append(ticker)
    
    st.markdown("---")
    
    # Forecast parameters
    st.subheader("🔮 Forecast Parameters")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        # Forecast period
        forecast_years = st.slider(
            "Forecast Period (Years)",
            min_value=1,
            max_value=10,
            value=3,
            step=1,
            key="forecast_years"
        )
    
    with col2:
        # Number of simulations
        num_simulations = st.select_slider(
            "Simulation Quality",
            options=[100, 500, 1000, 2000, 5000],
            value=1000,
            key="forecast_sims",
            help="Higher = more accurate but slower"
        )
    
    with col3:
        st.write("")  # Spacing
        st.write("")  # Spacing
        # Generate forecast button
        forecast_button = st.button("🔮 Generate Forecast", use_container_width=True, type="primary")
    
    # Comparison options
    st.markdown("### 📊 Compare Strategies")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        compare_equal = st.checkbox("Equal Weight Portfolio", value=True, help="Compare with equal-weighted portfolio")
    
    with col2:
        compare_optimised = st.checkbox("Optimised Portfolio", value=True, help="Compare with mean-variance optimised portfolio")
    
    with col3:
        use_custom = st.checkbox("Custom Weights", value=False, help="Define custom portfolio weights")
    
    # Custom weights input
    custom_weights = None
    if use_custom:
        st.markdown("**Enter Custom Weights (must sum to 100%)**")
        weight_cols = st.columns(min(len(holdings), 5))
        custom_weights = []
        
        for i, ticker in enumerate(tickers):
            with weight_cols[i % 5]:
                weight = st.number_input(
                    f"{ticker} %",
                    min_value=0.0,
                    max_value=100.0,
                    value=100.0 / len(tickers),
                    step=1.0,
                    key=f"custom_weight_{i}"
                )
                custom_weights.append(weight / 100.0)
        
        weight_sum = sum(custom_weights)
        if abs(weight_sum - 1.0) > 0.01:
            st.warning(f"⚠️ Weights sum to {weight_sum*100:.1f}% (should be 100%)")
    
    st.markdown("---")
    
    # Main content
    if forecast_button:
        if len(holdings) < 1:
            st.error("❌ Please enter at least 1 stock with an amount.")
            return
        
        with st.spinner(f"Fetching historical data for {len(holdings)} stocks..."):
            api = StockDataAPI()
            
            # Fetch historical data (1 year for display, more for calculations)
            all_data = {}
            failed_tickers = []
            
            # Get longer history for better statistics
            fetch_period = "5y" if lookback_period in ["2y", "5y"] else "2y"
            
            for ticker in tickers:
                data = api.get_historical_data(ticker, fetch_period)
                if data is not None and len(data) > 0:
                    all_data[ticker] = data['Close']
                else:
                    failed_tickers.append(ticker)
            
            if failed_tickers:
                st.warning(f"⚠️ Could not fetch data for: {', '.join(failed_tickers)}")
                # Remove failed tickers from holdings
                for ticker in failed_tickers:
                    if ticker in holdings:
                        del holdings[ticker]
            
            if len(all_data) < 1:
                st.error("❌ Could not fetch data for any stocks.")
                return
            
            # Create DataFrame with all closing prices
            prices_df = pd.DataFrame(all_data)
            prices_df = prices_df.dropna()
            
            st.session_state.forecast_prices = prices_df
            st.session_state.forecast_holdings = holdings
            st.session_state.forecast_lookback_period = lookback_period
            st.session_state.forecast_years_param = forecast_years
            st.session_state.forecast_sims_param = num_simulations
    
    # Display results if forecast has been generated
    if 'forecast_prices' in st.session_state:
        prices_df = st.session_state.forecast_prices
        holdings = st.session_state.forecast_holdings
        lookback_period = st.session_state.forecast_lookback_period
        forecast_years = st.session_state.forecast_years_param
        num_simulations = st.session_state.forecast_sims_param
        
        tickers = list(holdings.keys())
        total_invested = sum(holdings.values())
        
        # Create forecaster
        with st.spinner("Generating forecast..."):
            forecaster = PortfolioForecaster(prices_df, holdings)
            
            # Generate forecasts for current portfolio
            forecast_results = forecaster.forecast_portfolio(
                forecast_years=forecast_years,
                lookback_period=lookback_period,
                num_simulations=num_simulations
            )
            
            # Generate comparison forecasts
            comparison_forecasts = {
                'current': forecast_results['portfolio_forecast']
            }
            comparison_labels = {
                'current': 'Current Holdings'
            }
            
            # Equal weight portfolio
            if compare_equal:
                equal_weights = np.array([1.0 / len(tickers)] * len(tickers))
                equal_forecast = forecaster.forecast_portfolio(
                    forecast_years=forecast_years,
                    lookback_period=lookback_period,
                    num_simulations=num_simulations,
                    weights=equal_weights
                )
                comparison_forecasts['equal'] = equal_forecast['portfolio_forecast']
                comparison_labels['equal'] = 'Equal Weight'
            
            # Optimised portfolio
            if compare_optimised:
                try:
                    # Calculate returns for optimisation
                    returns_df = prices_df.pct_change().dropna()
                    optimiser = PortfolioOptimizer(returns_df)
                    
                    # Get max Sharpe weights
                    max_sharpe = optimiser.optimize_max_sharpe()
                    optimised_weights = max_sharpe['weights']
                    
                    optimised_forecast = forecaster.forecast_portfolio(
                        forecast_years=forecast_years,
                        lookback_period=lookback_period,
                        num_simulations=num_simulations,
                        weights=optimised_weights
                    )
                    comparison_forecasts['max_sharpe'] = optimised_forecast['portfolio_forecast']
                    comparison_labels['max_sharpe'] = f'Optimised (Sharpe: {max_sharpe["sharpe_ratio"]:.2f})'
                    
                    # Store optimiser results
                    st.session_state.optimiser_result = max_sharpe
                except Exception as e:
                    st.warning(f"Could not optimise portfolio: {e}")
            
            # Custom weights portfolio
            if use_custom and custom_weights is not None and abs(sum(custom_weights) - 1.0) <= 0.01:
                custom_forecast = forecaster.forecast_portfolio(
                    forecast_years=forecast_years,
                    lookback_period=lookback_period,
                    num_simulations=num_simulations,
                    weights=np.array(custom_weights)
                )
                comparison_forecasts['custom'] = custom_forecast['portfolio_forecast']
                comparison_labels['custom'] = 'Custom Weights'
        
        # Display portfolio summary
        st.subheader("💰 Portfolio Summary")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Invested", f"${total_invested:,.2f}")
        
        with col2:
            # Calculate current value
            current_value = 0
            for ticker, shares in forecast_results['shares_owned'].items():
                current_price = forecast_results['stats'][ticker]['current_price']
                current_value += shares * current_price
            st.metric("Current Value", f"${current_value:,.2f}")
        
        with col3:
            gain_loss = current_value - total_invested
            gain_loss_pct = (gain_loss / total_invested * 100) if total_invested > 0 else 0
            st.metric("Gain/Loss", f"${gain_loss:,.2f}", f"{gain_loss_pct:.2f}%")
        
        with col4:
            st.metric("Number of Holdings", len(holdings))
        
        st.markdown("---")
        
        # Portfolio forecast plot - comparison
        if len(comparison_forecasts) > 1:
            st.subheader("📈 Portfolio Strategy Comparison")
            comparison_plot = create_comparison_plot(
                comparison_forecasts,
                total_invested,
                comparison_labels
            )
            st.plotly_chart(comparison_plot, use_container_width=True)
            
            # Comparison table
            st.markdown("### 📊 Strategy Performance Comparison")
            
            comparison_data = []
            for strategy, forecast_df in comparison_forecasts.items():
                if not forecast_df.empty:
                    final_median = forecast_df['Median'].iloc[-1]
                    final_lower = forecast_df['Lower_5'].iloc[-1]
                    final_upper = forecast_df['Upper_95'].iloc[-1]
                    
                    # Calculate annualised return (CAGR)
                    years = forecast_years
                    cagr = (pow(final_median / total_invested, 1.0 / years) - 1) * 100
                    pessimistic_cagr = (pow(final_lower / total_invested, 1.0 / years) - 1) * 100
                    optimistic_cagr = (pow(final_upper / total_invested, 1.0 / years) - 1) * 100
                    
                    comparison_data.append({
                        'Strategy': comparison_labels.get(strategy, strategy),
                        'Final Value': f"${final_median:,.2f}",
                        'Annual Return (CAGR)': f"{cagr:.2f}%",
                        'Pessimistic CAGR': f"{pessimistic_cagr:.2f}%",
                        'Optimistic CAGR': f"{optimistic_cagr:.2f}%",
                        'Total Return': f"{((final_median - total_invested) / total_invested * 100):.1f}%"
                    })
            
            if comparison_data:
                comparison_df_display = pd.DataFrame(comparison_data)
                st.dataframe(comparison_df_display, use_container_width=True, hide_index=True)
            
            # Show optimised weights if available
            if 'optimiser_result' in st.session_state and compare_optimised:
                st.markdown("### 🎯 Optimised Portfolio Weights")
                opt_result = st.session_state.optimiser_result
                
                weights_data = []
                for ticker, weight in zip(tickers, opt_result['weights']):
                    if weight > 0.01:  # Only show weights > 1%
                        weights_data.append({
                            'Ticker': ticker,
                            'Weight': f"{weight*100:.1f}%",
                            'Allocation': f"${total_invested * weight:,.2f}"
                        })
                
                if weights_data:
                    weights_df = pd.DataFrame(weights_data)
                    st.dataframe(weights_df, use_container_width=True, hide_index=True)
        else:
            st.subheader("📈 Total Portfolio Forecast")
        
        # Calculate historical portfolio value
        historical_value = pd.Series(0, index=prices_df.tail(252).index)
        for ticker, shares in forecast_results['shares_owned'].items():
            if ticker in prices_df.columns:
                historical_value += prices_df[ticker].tail(252) * shares
        
        portfolio_plot = create_portfolio_value_plot(
            historical_value,
            forecast_results['portfolio_forecast'],
            total_invested
        )
        st.plotly_chart(portfolio_plot, use_container_width=True)
        
        # Forecast statistics
        if not forecast_results['portfolio_forecast'].empty:
            final_median = forecast_results['portfolio_forecast']['Median'].iloc[-1]
            final_lower = forecast_results['portfolio_forecast']['Lower_5'].iloc[-1]
            final_upper = forecast_results['portfolio_forecast']['Upper_95'].iloc[-1]
            
            st.subheader(f"📊 Projected Value in {forecast_years} Years")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric(
                    "Expected Value (Median)",
                    f"${final_median:,.2f}",
                    f"{((final_median - total_invested) / total_invested * 100):.1f}%"
                )
            
            with col2:
                st.metric(
                    "Pessimistic (5th %ile)",
                    f"${final_lower:,.2f}",
                    f"{((final_lower - total_invested) / total_invested * 100):.1f}%"
                )
            
            with col3:
                st.metric(
                    "Optimistic (95th %ile)",
                    f"${final_upper:,.2f}",
                    f"{((final_upper - total_invested) / total_invested * 100):.1f}%"
                )
        
        st.markdown("---")
        
        # Individual stock forecasts
        st.subheader("📉 Individual Stock Forecasts")
        
        for ticker in tickers:
            if ticker in forecast_results['individual_forecasts']:
                with st.expander(f"📊 {ticker} - ${holdings[ticker]:,.2f} invested"):
                    forecast_data = forecast_results['individual_forecasts'][ticker]
                    historical_prices = prices_df[ticker].tail(252)
                    
                    # Create plot
                    stock_plot = create_forecast_plot(
                        historical_prices,
                        forecast_data,
                        ticker,
                        holdings[ticker]
                    )
                    st.plotly_chart(stock_plot, use_container_width=True)
                    
                    # Statistics
                    stats = forecast_results['stats'][ticker]
                    shares = forecast_results['shares_owned'][ticker]
                    
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        st.metric("Shares Owned", f"{shares:.4f}")
                    
                    with col2:
                        st.metric("Current Price", f"${stats['current_price']:.2f}")
                    
                    with col3:
                        st.metric("Annual Return", f"{stats['mean_return']:.2%}")
                    
                    with col4:
                        st.metric("Volatility", f"{stats['volatility']:.2%}")
                    
                    # Final forecast values
                    if not forecast_data.empty:
                        final_price_median = forecast_data['Median'].iloc[-1]
                        final_value_median = final_price_median * shares
                        
                        st.write(f"**Projected in {forecast_years} years:**")
                        st.write(f"- Expected Price: ${final_price_median:.2f}")
                        st.write(f"- Expected Value: ${final_value_median:,.2f}")
                        st.write(f"- Expected Return: {((final_value_median - holdings[ticker]) / holdings[ticker] * 100):.1f}%")
        
        # Disclaimer
        st.markdown("---")
        st.info("""
        **⚠️ Disclaimer:** These forecasts are based on historical data and statistical models. 
        They do not guarantee future performance. Actual results may vary significantly. 
        This is not financial advice. Always consult with a financial advisor before making investment decisions.
        """)


def portfolio_optimisation_tab():
    """Portfolio optimisation tab content"""
    
    st.markdown("---")
    
    # Main content area for inputs
    st.subheader("⚙️ Portfolio Setup")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        # Number of stocks
        num_stocks = st.number_input(
            "Number of Stocks",
            min_value=2,
            max_value=10,
            value=4,
            step=1
        )
    
    with col2:
        # Time period
        period_options = {
            "6 Months": "6mo",
            "1 Year": "1y",
            "2 Years": "2y",
            "3 Years": "3y",
            "5 Years": "5y"
        }
        
        period_label = st.selectbox(
            "Historical Period",
            options=list(period_options.keys()),
            index=1  # Default to 1 Year
        )
        period = period_options[period_label]
    
    # Input tickers
    st.markdown("### Enter Stock Tickers")
    tickers = []
    
    # Create columns for ticker inputs
    cols_per_row = 5
    for i in range(num_stocks):
        if i % cols_per_row == 0:
            cols = st.columns(cols_per_row)
        
        with cols[i % cols_per_row]:
            ticker = st.text_input(
                f"Stock {i+1}",
                value=["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA", "NVDA", "JPM", "META", "NFLX", "DIS"][i] if i < 10 else "",
                key=f"opt_ticker_{i}",
                label_visibility="visible"
            ).upper()
            if ticker:
                tickers.append(ticker)
    
    st.markdown("---")
    
    # Optimisation parameters
    st.subheader("🎯 Optimisation Parameters")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        # Risk-free rate
        risk_free_rate = st.number_input(
            "Risk-Free Rate (%)",
            min_value=0.0,
            max_value=10.0,
            value=2.0,
            step=0.1
        ) / 100
    
    with col2:
        # Number of random portfolios
        num_random = st.slider(
            "Random Portfolios",
            min_value=1000,
            max_value=10000,
            value=5000,
            step=1000
        )
    
    with col3:
        st.write("")  # Spacing
        st.write("")  # Spacing
        # Optimise button
        optimise_button = st.button("🎯 Optimise Portfolio", use_container_width=True, type="primary")
    
    st.markdown("---")
    
    # Main content
    if optimise_button:
        if len(tickers) < 2:
            st.error("❌ Please enter at least 2 stock tickers.")
            return
        
        with st.spinner(f"Fetching data for {len(tickers)} stocks..."):
            api = StockDataAPI()
            
            # Fetch historical data for all tickers
            all_data = {}
            failed_tickers = []
            
            for ticker in tickers:
                data = api.get_historical_data(ticker, period)
                if data is not None and len(data) > 0:
                    all_data[ticker] = data['Close']
                else:
                    failed_tickers.append(ticker)
            
            if failed_tickers:
                st.warning(f"⚠️ Could not fetch data for: {', '.join(failed_tickers)}")
            
            if len(all_data) < 2:
                st.error("❌ Need at least 2 valid tickers to optimise.")
                return
            
            # Create DataFrame with all closing prices
            prices_df = pd.DataFrame(all_data)
            prices_df = prices_df.dropna()
            
            # Calculate returns
            returns_df = prices_df.pct_change().dropna()
            
            st.session_state.portfolio_prices = prices_df
            st.session_state.portfolio_returns = returns_df
            st.session_state.portfolio_tickers = list(all_data.keys())
            st.session_state.risk_free_rate = risk_free_rate
            st.session_state.num_random = num_random
    
    # Display results if optimisation has been run
    if 'portfolio_returns' in st.session_state:
        returns_df = st.session_state.portfolio_returns
        tickers = st.session_state.portfolio_tickers
        risk_free_rate = st.session_state.risk_free_rate
        num_random = st.session_state.num_random
        
        # Create optimiser
        optimiser = PortfolioOptimizer(returns_df)
        
        # Calculate optimal portfolios
        max_sharpe_portfolio = optimiser.optimize_max_sharpe(risk_free_rate)
        min_vol_portfolio = optimiser.optimize_min_volatility()
        
        # Display summary metrics
        st.subheader("🎯 Optimal Portfolios")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 🌟 Maximum Sharpe Ratio Portfolio")
            st.metric("Expected Return", f"{max_sharpe_portfolio['return']:.2%}")
            st.metric("Volatility", f"{max_sharpe_portfolio['volatility']:.2%}")
            st.metric("Sharpe Ratio", f"{max_sharpe_portfolio['sharpe_ratio']:.2f}")
            
            # Show weights
            st.markdown("**Portfolio Weights:**")
            for ticker, weight in zip(tickers, max_sharpe_portfolio['weights']):
                if weight > 0.01:  # Only show weights > 1%
                    st.write(f"- {ticker}: {weight:.1%}")
        
        with col2:
            st.markdown("### 💎 Minimum Volatility Portfolio")
            st.metric("Expected Return", f"{min_vol_portfolio['return']:.2%}")
            st.metric("Volatility", f"{min_vol_portfolio['volatility']:.2%}")
            
            # Show weights
            st.markdown("**Portfolio Weights:**")
            for ticker, weight in zip(tickers, min_vol_portfolio['weights']):
                if weight > 0.01:  # Only show weights > 1%
                    st.write(f"- {ticker}: {weight:.1%}")
        
        st.markdown("---")
        
        # Generate random portfolios for visualisation
        with st.spinner("Generating efficient frontier..."):
            random_portfolios = optimiser.generate_random_portfolios(
                num_portfolios=num_random,
                risk_free_rate=risk_free_rate
            )
        
        # Plot efficient frontier
        st.subheader("📈 Efficient Frontier")
        frontier_plot = create_efficient_frontier_plot(
            optimiser,
            tickers,
            random_portfolios
        )
        st.plotly_chart(frontier_plot, use_container_width=True)
        
        # Portfolio weights visualisation
        st.subheader("📊 Portfolio Allocation")
        
        col1, col2 = st.columns(2)
        
        with col1:
            max_sharpe_pie = create_weights_chart(
                max_sharpe_portfolio['weights'],
                tickers,
                "Max Sharpe Ratio Portfolio"
            )
            st.plotly_chart(max_sharpe_pie, use_container_width=True)
        
        with col2:
            min_vol_pie = create_weights_chart(
                min_vol_portfolio['weights'],
                tickers,
                "Min Volatility Portfolio"
            )
            st.plotly_chart(min_vol_pie, use_container_width=True)
        
        # Correlation matrix
        st.subheader("🔗 Correlation Matrix")
        corr_matrix = returns_df.corr()
        
        fig = go.Figure(data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.columns,
            colorscale='RdBu',
            zmid=0,
            text=corr_matrix.values,
            texttemplate='%{text:.2f}',
            textfont={"size": 10},
            colorbar=dict(title="Correlation")
        ))
        
        fig.update_layout(
            title='Asset Correlation Matrix',
            height=500,
            template='plotly_white'
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Summary statistics
        with st.expander("📋 Individual Asset Statistics"):
            stats_df = pd.DataFrame({
                'Ticker': tickers,
                'Annual Return': [optimiser.mean_returns[t] for t in tickers],
                'Annual Volatility': [np.sqrt(optimiser.cov_matrix.loc[t, t]) for t in tickers],
                'Sharpe Ratio': [(optimiser.mean_returns[t] - risk_free_rate) / 
                                np.sqrt(optimiser.cov_matrix.loc[t, t]) for t in tickers]
            })
            
            # Format as percentages
            stats_df['Annual Return'] = stats_df['Annual Return'].apply(lambda x: f"{x:.2%}")
            stats_df['Annual Volatility'] = stats_df['Annual Volatility'].apply(lambda x: f"{x:.2%}")
            stats_df['Sharpe Ratio'] = stats_df['Sharpe Ratio'].apply(lambda x: f"{x:.2f}")
            
            st.dataframe(stats_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
