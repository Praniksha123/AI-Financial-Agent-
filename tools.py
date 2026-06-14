import yfinance as yf
import json
import re
from newsapi import NewsApiClient
import os
import pandas as pd
from ta.trend import SMAIndicator
from ta.momentum import RSIIndicator
import time
import plotly.graph_objects as go
from plotly.subplots import make_subplots

def analyze_query_intent(query: str, llm):
    """Uses LLM to detect intent (invest/compare/analyze), extract symbols, and investment amount."""
    prompt = f"""You are a strict financial analysis intent router.
Read the user's query: '{query}'
Determine the user's intent from the following 3 options:
1. 'compare': If they want to compare two or more stocks/indices.
2. 'invest': If they are asking for investment recommendations, where to invest, suggesting stocks, or mention an amount they want to invest.
3. 'analyze': For single stock fundamental/technical analysis or any general query not fitting the above.

Identify all companies or indices mentioned and convert them to Yahoo Finance symbols:
- Indian stocks: append '.NS' (e.g., TCS -> 'TCS.NS', Reliance -> 'RELIANCE.NS', HDFC Bank -> 'HDFCBANK.NS')
- US stocks: use standard ticker (e.g., 'AAPL', 'TSLA')
- Nifty / Nifty 50: use '^NSEI'
- Sensex: use '^BSESN'
If none are found, return an empty list.

Also extract the investment amount as an integer if specified (e.g., "50,000" -> 50000). If not, return null.

Return ONLY a valid JSON object matching exactly this structure, no markdown blocks, no other text:
{{
  "intent": "invest",
  "symbols": ["SYMBOL1", "SYMBOL2"],
  "amount": 50000
}}"""
    
    try:
        response = llm.invoke(prompt)
        text = response.content.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1]
        if text.endswith("```"):
            text = text.rsplit("\n", 1)[0]
        
        data = json.loads(text.strip())
        return data
    except Exception as e:
        print(f"Error parsing JSON intent: {e}")
        return {"intent": "analyze", "symbols": [], "amount": None}

def get_stock_data(symbol: str):
    """Fetch recent historical market data suitable for comprehensive technical analysis."""
    try:
        stock = yf.Ticker(symbol)
        hist = stock.history(period="6mo")
        if hist.empty:
            return None
        return hist
    except Exception:
        return None

def calculate_rsi(close_series, window=14):
    """Calculates exactly the 14-day RSI utilizing the ta library."""
    rsi_indicator = RSIIndicator(close=close_series, window=window)
    return rsi_indicator.rsi()

def get_trend(hist: pd.DataFrame):
    """Computes technical indicators and determines the strict logic-based market trend."""
    if len(hist) < 20:
        return None, None, None, None
    
    # Calculate SMA (20)
    sma_20 = SMAIndicator(close=hist['Close'], window=20).sma_indicator()
    
    # Calculate RSI (14)
    rsi_14 = calculate_rsi(hist['Close'])
    
    latest_price = hist['Close'].iloc[-1]
    latest_sma = sma_20.iloc[-1]
    latest_rsi = rsi_14.iloc[-1]
    
    # Trend Logic
    trend = "Bullish 📈" if latest_price > latest_sma else "Bearish 📉"
    
    # RSI Logic
    if latest_rsi < 30:
        rsi_signal = "Oversold - Buy Signal"
    elif latest_rsi > 70:
        rsi_signal = "Overbought - Sell Signal"
    else:
        rsi_signal = "Neutral"
        
    return trend, latest_rsi, rsi_signal, latest_price

def get_news(query: str, limit=3):
    """Fetches high-quality financial news articles correlating to the specific company."""
    try:
        api_key = os.getenv("NEWS_API_KEY")
        if not api_key:
            return []
            
        newsapi = NewsApiClient(api_key=api_key)
        # Sort by publish date for most relevant news
        articles = newsapi.get_everything(q=query, page_size=limit, language="en", sort_by="publishedAt")
        
        result = []
        for a in articles.get('articles', []):
            result.append({"title": a['title'], "url": a['url']})
        return result
    except Exception:
        return []

def generate_analysis(llm, stock_symbol, trend_info, news_text, rag_knowledge=""):
    """Generates the final AI response applying a robust retry fallback loop to capture API interruptions."""
    prompt = f"""You are a professional financial analyst.

Analyze the stock {stock_symbol}.

Market Trend:
{trend_info}

Related News Highlights:
{news_text}

Financial Knowledge Base:
{rag_knowledge}

Use stock data, news sentiment, and financial knowledge.

Write exactly ONE paragraph (90–110 words).

Include:
- Buy/Hold/Sell recommendation with confidence
- Reason using trend + news
- Future outlook (short-term + long-term)
- Risk level explanation

Avoid:
- Bullet points
- Generic sentences
- Repetition"""
    
    # Retry loop configuration (Execute max 3 times with 5 second delay)
    retries = 3
    for attempt in range(retries):
        try:
            response = llm.invoke(prompt)
            return response.content
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(5)
            else:
                return f"⚠️ Temporary server issue. API failed after {retries} retry attempts. Please try again in a few seconds."

def plot_stock_chart(hist: pd.DataFrame, ticker: str, chart_type: str = "Line"):
    """Generates an advanced interactive Plotly chart with price and volume."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, 
                        vertical_spacing=0.03, subplot_titles=(f'{ticker} Price', 'Volume'), 
                        row_width=[0.2, 0.7])
    
    # 20-day Moving Average calculation
    if len(hist) >= 20:
        sma_20 = SMAIndicator(close=hist['Close'], window=20).sma_indicator()
        fig.add_trace(go.Scatter(x=hist.index, y=sma_20, mode='lines', 
                                 name='SMA (20)', line=dict(color='orange', width=1.5)), 
                      row=1, col=1)

    # Plot Price Trace (Line or Candlestick)
    if chart_type == "Candlestick":
        fig.add_trace(go.Candlestick(x=hist.index,
                                     open=hist['Open'], high=hist['High'],
                                     low=hist['Low'], close=hist['Close'],
                                     name='Price'),
                      row=1, col=1)
    else:
        fig.add_trace(go.Scatter(x=hist.index, y=hist['Close'], mode='lines', 
                                 name='Close Price', line=dict(color='red', width=2)), 
                      row=1, col=1)
        
    # Plot Volume Bars
    # Assign green to positive candle logic (Close >= Open), else red
    colors = ['rgba(0, 255, 0, 0.5)' if close >= open else 'rgba(255, 0, 0, 0.5)' 
              for close, open in zip(hist['Close'], hist['Open'])]
    fig.add_trace(go.Bar(x=hist.index, y=hist['Volume'], name='Volume', marker=dict(color=colors)), 
                  row=2, col=1)
    
    fig.update_layout(
        template="plotly_dark",
        hovermode="x unified",
        title_text=f"{ticker} Market Chart",
        xaxis_rangeslider_visible=False,
        height=450,
        showlegend=True,
        margin=dict(l=20, r=20, t=50, b=20)
    )
    
    # Disable subxaxes rangeslider overriding
    fig.update_xaxes(rangeslider_visible=False)
    
    return fig

def get_short_term_trend(hist: pd.DataFrame):
    """Analyses short term 3-day trend for investment recommendations."""
    if hist is None or len(hist) < 3:
        return "Neutral"
    
    closes = hist['Close'].tail(3).values
    if closes[0] < closes[1] < closes[2] or closes[0] * 1.01 < closes[2]:
        return "Bullish"
    elif closes[0] > closes[1] > closes[2] or closes[0] * 0.99 > closes[2]:
        return "Bearish"
    else:
        return "Neutral"

def generate_investment_recommendation(llm, amount, stock_trends_info):
    """Generates the structured investment allocation based on short-term trend."""
    amount_text = f"a total of ₹{amount}" if amount else "your available funds"
    
    prompt = f"""You are a smart financial portfolio manager.
The user wants to invest {amount_text}.
Here is the 3-day short-term trend for some strong foundation stocks:
{stock_trends_info}

Write a short allocation recommendation (90-120 words).
1. Allocate more funds to Bullish stocks.
2. Allocate moderate funds to Neutral stocks.
3. Suggest avoiding or strictly minimizing Bearish stocks.
Be crisp, professional, and directly state the suggested allocation. No technical jargon. Never mention markdown or exact numbers if not necessary, but do output a logical reasoning."""
    
    try:
        response = llm.invoke(prompt)
        return response.content
    except Exception:
        return "⚠️ Temporary server issue while generating recommendations."

def plot_comparison_chart(hist_dict: dict):
    """Plots a percentage return comparison line chart for multiple symbols."""
    fig = go.Figure()
    
    for symbol, df in hist_dict.items():
        if df is not None and not df.empty:
            # Normalize to percentage return from the start of the timeframe
            base_price = df['Close'].iloc[0]
            pct_return = ((df['Close'] - base_price) / base_price) * 100
            
            fig.add_trace(go.Scatter(
                x=df.index, 
                y=pct_return, 
                mode='lines',
                name=symbol,
                hovertemplate='%{y:.2f}% return<extra></extra>'
            ))
            
    fig.update_layout(
        template="plotly_dark",
        hovermode="x unified",
        title_text="Multi-Asset Performance Comparison (% Return, 6 Month)",
        yaxis_title="Percentage Return (%)",
        xaxis_title="Date",
        height=450,
        showlegend=True,
        margin=dict(l=20, r=20, t=50, b=20)
    )
    return fig

def generate_comparison_analysis(llm, summary_data):
    """Generates a brief comparative analysis based on the performance summary Data."""
    prompt = f"""You are a professional financial analyst.
The user requested a comparison of multiple assets. Here is their performance summary over the last 6 months:
{summary_data}

Write exactly ONE paragraph (90-110 words) comparing these.
- Mention which asset performed best.
- Provide a brief hypothesis based on general market knowledge.
- Make a brief concluding outlook for the comparison pair.
"""
    try:
        res = llm.invoke(prompt)
        return res.content
    except Exception:
        return "⚠️ Temporary server issue while generating comparative analysis."