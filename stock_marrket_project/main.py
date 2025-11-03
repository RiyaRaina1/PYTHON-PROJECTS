# Import necessary libraries
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Set up plotting style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

print("📈 Stock Market Trend Analysis Project")
print("=" * 50)

# 1. DATA ACQUISITION
def fetch_stock_data(ticker, period="2y"):
    """
    Fetch historical stock data from Yahoo Finance
    """
    print(f"📥 Fetching data for {ticker}...")
    stock = yf.Ticker(ticker)
    data = stock.history(period=period)
    
    # Basic info about the stock
    info = stock.info
    print(f"✅ Data fetched successfully!")
    print(f"   Company: {info.get('longName', 'N/A')}")
    print(f"   Sector: {info.get('sector', 'N/A')}")
    print(f"   Data Range: {data.index[0].strftime('%Y-%m-%d')} to {data.index[-1].strftime('%Y-%m-%d')}")
    print(f"   Total Trading Days: {len(data)}")
    
    return data, info

# 2. TECHNICAL INDICATORS
def calculate_technical_indicators(data):
    """
    Calculate various technical indicators for trend analysis
    """
    df = data.copy()
    
    # Moving Averages
    df['SMA_20'] = df['Close'].rolling(window=20).mean()
    df['SMA_50'] = df['Close'].rolling(window=50).mean()
    df['SMA_200'] = df['Close'].rolling(window=200).mean()
    
    df['EMA_12'] = df['Close'].ewm(span=12).mean()
    df['EMA_26'] = df['Close'].ewm(span=26).mean()
    
    # RSI (Relative Strength Index)
    def calculate_rsi(prices, window=14):
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    df['RSI_14'] = calculate_rsi(df['Close'])
    
    # MACD (Moving Average Convergence Divergence)
    df['MACD'] = df['EMA_12'] - df['EMA_26']
    df['MACD_Signal'] = df['MACD'].ewm(span=9).mean()
    df['MACD_Histogram'] = df['MACD'] - df['MACD_Signal']
    
    # Bollinger Bands
    df['BB_Middle'] = df['Close'].rolling(window=20).mean()
    bb_std = df['Close'].rolling(window=20).std()
    df['BB_Upper'] = df['BB_Middle'] + (bb_std * 2)
    df['BB_Lower'] = df['BB_Middle'] - (bb_std * 2)
    df['BB_Width'] = df['BB_Upper'] - df['BB_Lower']
    
    # Price-based features
    df['Daily_Return'] = df['Close'].pct_change()
    df['Volatility'] = df['Daily_Return'].rolling(window=20).std()
    df['Price_Change'] = df['Close'].diff()
    
    # Volume-based indicators
    df['Volume_SMA'] = df['Volume'].rolling(window=20).mean()
    df['Volume_Ratio'] = df['Volume'] / df['Volume_SMA']
    
    return df

# 3. TREND ANALYSIS FUNCTIONS
def identify_trend_signals(df):
    """
    Identify buy/sell signals based on technical indicators
    """
    signals = pd.DataFrame(index=df.index)
    
    # Moving Average Crossovers
    signals['MA_Crossover'] = np.where(df['SMA_20'] > df['SMA_50'], 1, -1)
    signals['Golden_Cross'] = np.where((df['SMA_50'] > df['SMA_200']) & 
                                      (df['SMA_50'].shift(1) <= df['SMA_200'].shift(1)), 1, 0)
    signals['Death_Cross'] = np.where((df['SMA_50'] < df['SMA_200']) & 
                                     (df['SMA_50'].shift(1) >= df['SMA_200'].shift(1)), 1, 0)
    
    # RSI Signals
    signals['RSI_Overbought'] = np.where(df['RSI_14'] > 70, 1, 0)
    signals['RSI_Oversold'] = np.where(df['RSI_14'] < 30, 1, 0)
    signals['RSI_Neutral'] = np.where((df['RSI_14'] >= 30) & (df['RSI_14'] <= 70), 1, 0)
    
    # MACD Signals
    signals['MACD_Bullish'] = np.where(df['MACD'] > df['MACD_Signal'], 1, 0)
    signals['MACD_Bearish'] = np.where(df['MACD'] < df['MACD_Signal'], 1, 0)
    
    # Bollinger Band Signals
    signals['BB_Upper_Break'] = np.where(df['Close'] > df['BB_Upper'], 1, 0)
    signals['BB_Lower_Break'] = np.where(df['Close'] < df['BB_Lower'], 1, 0)
    signals['BB_Squeeze'] = np.where(df['BB_Width'] < df['BB_Width'].quantile(0.25), 1, 0)
    
    # Combined Signal Strength (Simple scoring system)
    signals['Bullish_Score'] = (signals['MA_Crossover'].replace(-1, 0) + 
                               signals['RSI_Oversold'] + 
                               signals['MACD_Bullish'] + 
                               signals['BB_Lower_Break'])
    
    signals['Bearish_Score'] = (abs(signals['MA_Crossover'].replace(1, 0)) + 
                               signals['RSI_Overbought'] + 
                               signals['MACD_Bearish'] + 
                               signals['BB_Upper_Break'])
    
    signals['Overall_Signal'] = signals['Bullish_Score'] - signals['Bearish_Score']
    
    return signals

# 4. VISUALIZATION FUNCTIONS
def create_comprehensive_plots(df, signals, ticker):
    """
    Create comprehensive visualization of stock data and indicators
    """
    fig = plt.figure(figsize=(20, 16))
    
    # 1. Price and Moving Averages
    ax1 = plt.subplot(4, 2, 1)
    plt.plot(df['Close'], label='Close Price', linewidth=2, alpha=0.8)
    plt.plot(df['SMA_20'], label='20-Day SMA', alpha=0.7)
    plt.plot(df['SMA_50'], label='50-Day SMA', alpha=0.7)
    plt.plot(df['SMA_200'], label='200-Day SMA', alpha=0.7)
    
    # Plot Golden/Death Crosses
    golden_crosses = signals[signals['Golden_Cross'] == 1].index
    death_crosses = signals[signals['Death_Cross'] == 1].index
    
    plt.scatter(golden_crosses, df.loc[golden_crosses, 'Close'], 
                color='green', marker='^', s=100, label='Golden Cross', zorder=5)
    plt.scatter(death_crosses, df.loc[death_crosses, 'Close'], 
                color='red', marker='v', s=100, label='Death Cross', zorder=5)
    
    plt.title(f'{ticker} - Price and Moving Averages')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 2. RSI
    ax2 = plt.subplot(4, 2, 2)
    plt.plot(df['RSI_14'], label='RSI (14)', linewidth=2)
    plt.axhline(y=70, color='r', linestyle='--', alpha=0.7, label='Overbought (70)')
    plt.axhline(y=30, color='g', linestyle='--', alpha=0.7, label='Oversold (30)')
    plt.axhline(y=50, color='gray', linestyle='--', alpha=0.5)
    plt.fill_between(df.index, 70, 100, alpha=0.2, color='red')
    plt.fill_between(df.index, 0, 30, alpha=0.2, color='green')
    plt.title('Relative Strength Index (RSI)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 100)
    
    # 3. MACD
    ax3 = plt.subplot(4, 2, 3)
    plt.plot(df['MACD'], label='MACD', linewidth=2)
    plt.plot(df['MACD_Signal'], label='Signal Line', linewidth=2)
    plt.bar(df.index, df['MACD_Histogram'], label='Histogram', alpha=0.3)
    plt.axhline(y=0, color='black', linestyle='-', alpha=0.5)
    plt.title('MACD Indicator')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 4. Bollinger Bands
    ax4 = plt.subplot(4, 2, 4)
    plt.plot(df['Close'], label='Close Price', linewidth=2)
    plt.plot(df['BB_Upper'], label='Upper Band', linestyle='--', alpha=0.7)
    plt.plot(df['BB_Middle'], label='Middle Band', linestyle='--', alpha=0.7)
    plt.plot(df['BB_Lower'], label='Lower Band', linestyle='--', alpha=0.7)
    plt.fill_between(df.index, df['BB_Upper'], df['BB_Lower'], alpha=0.1)
    plt.title('Bollinger Bands')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 5. Volume
    ax5 = plt.subplot(4, 2, 5)
    plt.bar(df.index, df['Volume'], alpha=0.7, label='Volume')
    plt.plot(df['Volume_SMA'], color='red', label='20-Day Volume MA')
    plt.title('Trading Volume')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 6. Daily Returns Distribution
    ax6 = plt.subplot(4, 2, 6)
    returns = df['Daily_Return'].dropna()
    plt.hist(returns, bins=50, alpha=0.7, edgecolor='black')
    plt.axvline(returns.mean(), color='red', linestyle='--', label=f'Mean: {returns.mean():.4f}')
    plt.axvline(returns.std(), color='orange', linestyle='--', label=f'Std: {returns.std():.4f}')
    plt.axvline(-returns.std(), color='orange', linestyle='--')
    plt.title('Daily Returns Distribution')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 7. Signal Strength Over Time
    ax7 = plt.subplot(4, 2, 7)
    plt.plot(signals['Overall_Signal'], label='Overall Signal Strength', linewidth=2)
    plt.axhline(y=0, color='black', linestyle='-', alpha=0.5)
    plt.fill_between(signals.index, 0, signals['Overall_Signal'], 
                    where=signals['Overall_Signal'] >= 0, alpha=0.3, color='green', label='Bullish')
    plt.fill_between(signals.index, 0, signals['Overall_Signal'], 
                    where=signals['Overall_Signal'] < 0, alpha=0.3, color='red', label='Bearish')
    plt.title('Combined Signal Strength')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 8. Cumulative Returns
    ax8 = plt.subplot(4, 2, 8)
    cumulative_returns = (1 + returns).cumprod()
    plt.plot(cumulative_returns, label=f'{ticker} Cumulative Return', linewidth=2)
    plt.axhline(y=1, color='black', linestyle='-', alpha=0.5)
    plt.title('Cumulative Returns')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return fig

# 5. PERFORMANCE ANALYSIS
def analyze_performance(df, signals):
    """
    Analyze the performance based on technical signals
    """
    # Calculate basic statistics
    returns = df['Daily_Return'].dropna()
    cumulative_return = (1 + returns).prod() - 1
    annual_return = (1 + cumulative_return) ** (252/len(returns)) - 1
    volatility = returns.std() * np.sqrt(252)
    sharpe_ratio = annual_return / volatility if volatility != 0 else 0
    
    # Signal-based returns
    df_signals = df.join(signals[['Overall_Signal']])
    bullish_days = df_signals[df_signals['Overall_Signal'] > 0]
    bearish_days = df_signals[df_signals['Overall_Signal'] < 0]
    neutral_days = df_signals[df_signals['Overall_Signal'] == 0]
    
    bull_return = bullish_days['Daily_Return'].mean() * 252 if len(bullish_days) > 0 else 0
    bear_return = bearish_days['Daily_Return'].mean() * 252 if len(bearish_days) > 0 else 0
    neutral_return = neutral_days['Daily_Return'].mean() * 252 if len(neutral_days) > 0 else 0
    
    print("\n📊 PERFORMANCE ANALYSIS")
    print("=" * 40)
    print(f"Total Period Return: {cumulative_return:.2%}")
    print(f"Annualized Return: {annual_return:.2%}")
    print(f"Annualized Volatility: {volatility:.2%}")
    print(f"Sharpe Ratio: {sharpe_ratio:.2f}")
    print(f"Max Single Day Gain: {returns.max():.2%}")
    print(f"Max Single Day Loss: {returns.min():.2%}")
    print(f"Positive Days: {(returns > 0).sum()} ({(returns > 0).mean():.1%})")
    print(f"Negative Days: {(returns < 0).sum()} ({(returns < 0).mean():.1%})")
    
    print(f"\n📈 SIGNAL PERFORMANCE:")
    print(f"Bullish Days: {len(bullish_days)} - Avg Annual Return: {bull_return:.2%}")
    print(f"Bearish Days: {len(bearish_days)} - Avg Annual Return: {bear_return:.2%}")
    print(f"Neutral Days: {len(neutral_days)} - Avg Annual Return: {neutral_return:.2%}")
    
    return {
        'cumulative_return': cumulative_return,
        'annual_return': annual_return,
        'volatility': volatility,
        'sharpe_ratio': sharpe_ratio,
        'bullish_days': len(bullish_days),
        'bearish_days': len(bearish_days)
    }

# 6. MAIN EXECUTION FUNCTION
def run_stock_analysis(ticker="AAPL", period="2y"):
    """
    Main function to run complete stock analysis
    """
    print(f"\n🎯 Analyzing {ticker} for the last {period}")
    print("=" * 60)
    
    # Fetch data
    data, info = fetch_stock_data(ticker, period)
    
    if data.empty:
        print(f"❌ No data found for {ticker}")
        return
    
    # Calculate technical indicators
    df = calculate_technical_indicators(data)
    
    # Identify trend signals
    signals = identify_trend_signals(df)
    
    # Create visualizations
    fig = create_comprehensive_plots(df, signals, ticker)
    
    # Performance analysis
    performance = analyze_performance(df, signals)
    
    # Current signal analysis
    current_signal = signals['Overall_Signal'].iloc[-1]
    current_rsi = df['RSI_14'].iloc[-1]
    current_price = df['Close'].iloc[-1]
    price_50ma = df['SMA_50'].iloc[-1]
    price_200ma = df['SMA_200'].iloc[-1]
    
    print(f"\n🔍 CURRENT ANALYSIS ({df.index[-1].strftime('%Y-%m-%d')})")
    print("=" * 40)
    print(f"Current Price: ${current_price:.2f}")
    print(f"50-Day MA: ${price_50ma:.2f} ({'Above' if current_price > price_50ma else 'Below'})")
    print(f"200-Day MA: ${price_200ma:.2f} ({'Above' if current_price > price_200ma else 'Below'})")
    print(f"RSI: {current_rsi:.1f} ({'Overbought' if current_rsi > 70 else 'Oversold' if current_rsi < 30 else 'Neutral'})")
    print(f"Overall Signal: {current_signal} ({'Bullish' if current_signal > 0 else 'Bearish' if current_signal < 0 else 'Neutral'})")
    
    # Trend summary
    trend_summary = []
    if current_price > price_200ma and price_50ma > price_200ma:
        trend_summary.append("📈 Long-term UPTREND (Price above 200MA)")
    elif current_price < price_200ma and price_50ma < price_200ma:
        trend_summary.append("📉 Long-term DOWNTREND (Price below 200MA)")
    else:
        trend_summary.append("➡️  Sideways/Transition Phase")
    
    if current_rsi > 70:
        trend_summary.append("⚠️  RSI indicates OVERBOUGHT conditions")
    elif current_rsi < 30:
        trend_summary.append("💰 RSI indicates OVERSOLD conditions")
    
    if current_signal > 2:
        trend_summary.append("🎯 STRONG BULLISH signals detected")
    elif current_signal < -2:
        trend_summary.append("🎯 STRONG BEARISH signals detected")
    
    print(f"\n💡 TREND SUMMARY:")
    for summary in trend_summary:
        print(f"   • {summary}")
    
    return df, signals, performance

# 7. COMPARATIVE ANALYSIS
def compare_multiple_stocks(tickers=["AAPL", "MSFT", "GOOGL"], period="1y"):
    """
    Compare multiple stocks
    """
    print(f"\n🔬 COMPARATIVE ANALYSIS OF {len(tickers)} STOCKS")
    print("=" * 50)
    
    performance_data = {}
    
    plt.figure(figsize=(15, 10))
    
    for i, ticker in enumerate(tickers):
        try:
            data, _ = fetch_stock_data(ticker, period)
            if not data.empty:
                df = calculate_technical_indicators(data)
                signals = identify_trend_signals(df)
                performance = analyze_performance(df, signals)
                performance_data[ticker] = performance
                
                # Normalize prices for comparison
                normalized_price = (data['Close'] / data['Close'].iloc[0]) * 100
                plt.plot(normalized_price, label=ticker, linewidth=2)
                
        except Exception as e:
            print(f"❌ Error analyzing {ticker}: {e}")
    
    plt.title('Stock Performance Comparison (Normalized to 100)')
    plt.xlabel('Date')
    plt.ylabel('Normalized Price (Base=100)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()
    
    # Create performance comparison table
    if performance_data:
        perf_df = pd.DataFrame(performance_data).T
        print("\n📊 PERFORMANCE COMPARISON TABLE")
        print("=" * 60)
        print(perf_df.round(4))

# RUN THE ANALYSIS
if __name__ == "__main__":
    # Analyze a single stock (you can change the ticker)
    df, signals, performance = run_stock_analysis("AAPL", "2y")
    
    # Uncomment to compare multiple stocks
    # compare_multiple_stocks(["AAPL", "MSFT", "GOOGL", "TSLA", "AMZN"], "1y")
    
    print("\n" + "=" * 60)
    print("✅ Stock Market Trend Analysis Complete!")
    print("💡 Remember: This is for educational purposes only.")
    print("📊 Always do your own research before making investment decisions.")
    print("=" * 60)