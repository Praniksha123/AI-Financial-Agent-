import streamlit as st
import matplotlib.pyplot as plt
import os
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from rag import get_knowledge
from tools import (
    analyze_query_intent, get_stock_data, get_trend, get_news, 
    generate_analysis, plot_stock_chart, get_short_term_trend,
    generate_investment_recommendation, plot_comparison_chart,
    generate_comparison_analysis
)

# Load environment logic
load_dotenv()

st.set_page_config(page_title="AI Financial Research Agent", layout="wide")

# Inject Custom CSS for better design
st.markdown("""
    <style>
    .main { padding-top: 1rem; }
    h1 { color: #1E88E5 !important; font-family: 'Inter', 'Segoe UI', sans-serif; font-weight: 700; }
    .stTextInput > div > div > input { border-radius: 8px; padding: 12px; font-size: 16px; border: 1px solid #d3d3d3; box-shadow: 0 2px 4px rgba(0,0,0,0.05); }
    .stTextInput > div > div > input:focus { border-color: #1E88E5; box-shadow: 0 0 5px rgba(30,136,229,0.3); }
    .stAlert { border-radius: 8px; }
    hr { margin-top: 2em; margin-bottom: 2em; border-color: #f0f2f6; }
    </style>
""", unsafe_allow_html=True)

st.title("📈 Smart AI Financial Assistant")
# Initialize LLM for both extraction and reasoning tasks
# Routing through Groq OpenAI-compatibility endpoint to fix previous 500 error key blockades
llm = ChatOpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
    model="llama-3.3-70b-versatile",
    temperature=0.3,
    max_tokens=300,
    verbose=False
)

# 1. USER INPUT (Free-text natural language support)
st.markdown("#### Welcome to your Smart Financial Assistant! 🚀")
user_query = st.text_input("ask", placeholder="Type your question here...", label_visibility="collapsed")

if user_query:
    intent_data = analyze_query_intent(user_query, llm)
    intent = intent_data.get("intent", "analyze")
    symbols = intent_data.get("symbols", [])
    amount = intent_data.get("amount", None)
    
    if intent == "invest":
        if not symbols:
            symbols = ["RELIANCE.NS", "INFY.NS", "HDFCBANK.NS"]
            st.info("No specific stocks mentioned. Analyzing stable blue-chip options (Reliance, Infosys, HDFC)...")
            
        st.subheader("💡 Investment Recommendation")
        
        # Calculate short term trends
        trends_info = []
        hist_data = {}
        for sym in symbols:
            df = get_stock_data(sym)
            if df is not None:
                trend = get_short_term_trend(df)
                price = df['Close'].iloc[-1]
                trends_info.append(f"{sym}: {trend} (Current Price: {price:.2f})")
                hist_data[sym] = df
        
        trends_text = "\n".join(trends_info)
        st.markdown(f"**Short-term market outlook (last 3 days):**\n" + "\n".join([f"- {t}" for t in trends_info]))
        
        # AI Recommendation
        if trends_info:
            recommendation = generate_investment_recommendation(llm, amount, trends_text)
            st.success(recommendation)
        else:
            st.error("Failed to retrieve market data for the selected stocks.")
            
        # Optional Visualization
        if len(hist_data) > 0:
            st.subheader("📉 Performance Comparison")
            fig = plot_comparison_chart(hist_data)
            st.plotly_chart(fig, use_container_width=True)

    elif intent == "compare":
        if len(symbols) < 2:
            st.warning("You asked to compare but I only found one valid symbol. Falling back to basic analysis.")
            intent = "analyze"  # fallback to analyze
        else:
            st.subheader("📊 Comparative Market Analysis")
            hist_data = {}
            summary_info = {}
            for sym in symbols:
                df = get_stock_data(sym)
                if df is not None and not df.empty:
                    hist_data[sym] = df
                    base_price = df['Close'].iloc[0]
                    curr_price = df['Close'].iloc[-1]
                    pct_return = ((curr_price - base_price) / base_price) * 100
                    summary_info[sym] = {"Return": pct_return, "Price": curr_price}
            
            if len(hist_data) < 2:
                 st.error("Not enough data to calculate comparison for multiple assets.")
            else:
                 # Interactive chart
                 fig = plot_comparison_chart(hist_data)
                 st.plotly_chart(fig, use_container_width=True)
                 
                 # Prepare text for AI
                 summary_text = "\n".join([f"{k}: {v['Return']:.2f}% return, latest price {v['Price']:.2f}" for k, v in summary_info.items()])
                 
                 col1, col2 = st.columns([1, 1])
                 with col1:
                     st.markdown("### Return Summary (6 Months)")
                     for sym, info in summary_info.items():
                         st.write(f"- **{sym}**: {info['Return']:.2f}%")
                         
                 with col2:
                     st.markdown("### AI Comparative Insight")
                     analysis = generate_comparison_analysis(llm, summary_text)
                     st.info(analysis)
                 
    if intent == "analyze":
        ticker = symbols[0] if symbols else "NONE"
        
        if ticker == "NONE":
            st.error("I couldn't identify a valid publicly-traded company name or stock ticker in your question. Please ensure you name a specific asset.")
        else:
            # Check if the query implies visualization
            query_lower = user_query.lower()
            needs_chart = any(word in query_lower for word in ["graph", "chart", "trend", "plot"])
            
            # 2. MARKET TREND ANALYSIS
            hist = get_stock_data(ticker)
                
            if hist is None:
                st.error(f"Invalid stock symbol '{ticker}' or detailed data is currently unavailable on Yahoo Finance global servers.")
            else:
                trend, rsi, rsi_signal, price = get_trend(hist)
                
                if trend is None:
                    st.error("Not enough historical data isolated to calculate the 20-day SMA and 14-day RSI indicators.")
                else:
                    st.subheader(f"📊 Fundamental Market Metrics for {ticker}")
                    trend_info = f"Trend: {trend} | RSI: {rsi:.2f} ({rsi_signal})"
                    st.write(f"**{trend_info}** | Latest Price: **{price:.2f}**")

                    # Render Plotly Chart interactively above AI analysis if requested
                    if needs_chart:
                        st.subheader(f"📈 {ticker} Interactive Chart")
                        chart_type = st.radio("Chart Type", ["Line", "Candlestick"], horizontal=True)
                        fig = plot_stock_chart(hist, ticker, chart_type=chart_type)
                        st.plotly_chart(fig, use_container_width=True)
                    
                    # Setup horizontal columns for balanced UX density
                    col1, col2 = st.columns([1, 1])
                    
                    # Fetch recent news context 
                    news_items = get_news(ticker)
                    news_text = " ".join([n['title'] for n in news_items]) if news_items else "No major news recently."

                    with col2:
                        # 6. EXTERNAL LINKS & NEWS SECTION
                        st.subheader("📰 Reference Links & Latest News")
                        
                        yahoo_link = f"https://finance.yahoo.com/quote/{ticker}"
                        st.markdown(f"📈 **[Yahoo Finance Live Profile for {ticker}]({yahoo_link})**")
                        st.markdown("---")
                        
                        if not news_items:
                            st.write("No latest news articles could be found.")
                        else:
                            for item in news_items:
                                st.markdown(f"🔹 [{item['title']}]({item['url']})")

                    with col1:
                        # 4. SMART ASSISTANT GENERATIVE ANALYSIS
                        st.subheader("🤖 Smart Assistant Recommendation")
                        
                        # Capture supplemental documentation info via RAG
                        rag_context = ""
                        if os.path.exists("finance_docs.txt"):
                            try:
                                rag_context = get_knowledge(ticker)
                            except Exception:
                                pass # Proceed seamlessly even if vector DB misses
                                
                        # 7. Execute analytical generator with robust error catch retries
                        analysis = generate_analysis(llm, ticker, trend_info, news_text, rag_context)
                        st.info(analysis)