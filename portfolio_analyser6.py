import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.express as px
import plotly.graph_objects as go
import warnings
warnings.filterwarnings('ignore')

try:
    from textblob import TextBlob
    TEXTBLOB_OK = True
except ImportError:
    TEXTBLOB_OK = False

try:
    import ta
    TA_OK = True
except ImportError:
    TA_OK = False

def calculate_sma(data, window):
    return data.rolling(window=window).mean()
def calculate_ema(data, window):
    return data.ewm(span=window, adjust=False).mean()
def calculate_rsi(data, window=14):
    delta = data.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

def safe_float(val):
    try:
        return float(str(val).strip())
    except (ValueError, TypeError):
        return None

class EnhancedPortfolioAnalyzer:
    def fetch_data(self, symbol, period="1y"):
        stock = yf.Ticker(symbol)
        hist = stock.history(period=period)
        if hist.empty: return None, None, None
        info = stock.info if hasattr(stock, "info") else {}
        news = []
        try:
            news = stock.news[:5] if hasattr(stock, "news") else []
        except: pass
        return hist, info, news

    def technicals(self, hist):
        res = {}
        cur = hist['Close'].iloc[-1]
        res['current_price'] = cur
        if TA_OK:
            try:
                res['sma_20'] = ta.trend.SMAIndicator(hist['Close'], 20).sma_indicator().iloc[-1]
                res['sma_50'] = ta.trend.SMAIndicator(hist['Close'], 50).sma_indicator().iloc[-1]
                res['sma_200'] = ta.trend.SMAIndicator(hist['Close'], 200).sma_indicator().iloc[-1]
                res['rsi'] = ta.momentum.RSIIndicator(hist['Close'], 14).rsi().iloc[-1]
                macd = ta.trend.MACD(hist['Close'])
                res['macd'], res['macd_signal'], res['macd_hist'] = macd.macd().iloc[-1], macd.macd_signal().iloc[-1], macd.macd_diff().iloc[-1]
                vol = ta.volatility.BollingerBands(hist['Close'], 20, 2)
                res['bb_width'] = (vol.bollinger_hband().iloc[-1] - vol.bollinger_lband().iloc[-1]) / vol.bollinger_mavg().iloc[-1] * 100
                res['adx'] = ta.trend.ADXIndicator(hist['High'], hist['Low'], hist['Close'], 14).adx().iloc[-1]
            except Exception:
                res = {}
        else:
            res['sma_20'] = calculate_sma(hist['Close'], 20).iloc[-1]
            res['sma_50'] = calculate_sma(hist['Close'], 50).iloc[-1]
            res['sma_200'] = calculate_sma(hist['Close'], 200).iloc[-1]
            res['rsi'] = calculate_rsi(hist['Close'], 14).iloc[-1]
            res['macd'] = res['macd_signal'] = res['macd_hist'] = 0
        res['volume_today'] = hist['Volume'].iloc[-1]
        res['volume_avg_20d'] = hist['Volume'].rolling(20).mean().iloc[-1] if len(hist) >= 20 else hist['Volume'].mean()
        res['trend_short'] = 'Bullish' if cur > res.get('sma_20', cur) else 'Bearish'
        res['trend_medium'] = 'Bullish' if cur > res.get('sma_50', cur) else 'Bearish'
        res['trend_long'] = 'Bullish' if cur > res.get('sma_200', cur) else 'Bearish'
        if len(hist) > 40:
            res['return_1w'] = (cur / hist['Close'].iloc[-6] - 1) * 100
            res['return_1m'] = (cur / hist['Close'].iloc[-21] - 1) * 100
        else:
            res['return_1w'] = res['return_1m'] = 0
        return res

    def parse_fundamentals(self, info):
        pf = lambda v: safe_float(v)*100 if safe_float(v) is not None and abs(safe_float(v)) < 1 else safe_float(v)
        f = {
            'pe': safe_float(info.get('trailingPE')),
            'roe': pf(info.get('returnOnEquity')),
            'de': safe_float(info.get('debtToEquity')),
            'profit_margin': pf(info.get('profitMargins')),
            'revenue_growth': pf(info.get('revenueGrowth')),
            'div_yield': pf(info.get('dividendYield')),
            'beta': safe_float(info.get('beta')),
        }
        return f

    def news_sentiment(self, news):
        if not (TEXTBLOB_OK and news):
            return {'avg_sentiment': 0, 'label': 'Neutral', 'news': []}
        vals = []
        items = []
        for n in news:
            t = (n.get('title','') + ' ' + (n.get('summary','') or '')).strip()
            try: s = TextBlob(t).sentiment.polarity; vals.append(s); items.append({'title': n.get('title',''), 'score': s})
            except: continue
        avg = np.mean(vals) if vals else 0
        return {
            'avg_sentiment': avg,
            'label': "Positive" if avg>0.15 else ("Negative" if avg<-0.15 else "Neutral"),
            'news': items[:5]
        }

    def generate_recommendation(self, symbol, cname):
        hist, info, news = self.fetch_data(symbol)
        if hist is None or hist.empty: return None
        t = self.technicals(hist)
        f = self.parse_fundamentals(info)
        s = self.news_sentiment(news)
        # --- Aggressive scoring and narrow HOLD ---
        tech, fund, senti, risk = 50, 50, 50, 50
        tech_r, fund_r, senti_r, risk_r = [], [], [], []

        ## Fundamentals (wider weights, sharper cutoffs)
        pe, roe, de, growth, pm, div, beta = f.get('pe'), f.get('roe'), f.get('de'), f.get('revenue_growth'), f.get('profit_margin'), f.get('div_yield'), f.get('beta')
        if pe is not None:
            if pe < 12: fund += 18; fund_r.append(f"Low P/E {pe:.1f}")
            elif pe > 30: fund -= 18; fund_r.append(f"High P/E {pe:.1f}")
        if roe is not None:
            if roe > 20: fund += 14; fund_r.append(f"High ROE {roe:.1f}%")
            elif roe < 7: fund -= 14; fund_r.append(f"Low ROE {roe:.1f}%")
        if growth is not None:
            if growth > 18: fund += 13; fund_r.append(f"Strong revenue growth {growth:.1f}%")
            elif growth < 0: fund -= 13; fund_r.append(f"Revenue decline {growth:.1f}%")
        if de is not None:
            if de < 0.3: fund += 13; fund_r.append(f"Low D/E {de:.2f}")
            elif de > 1.8: fund -= 13; fund_r.append(f"High D/E {de:.2f}")
        if pm is not None:
            if pm > 16: fund += 8; fund_r.append(f"Profit margin {pm:.1f}%")
            elif pm < 5: fund -= 8; fund_r.append(f"Low margin {pm:.1f}%")
        if div and div > 2.5: fund += 6; fund_r.append(f"Div yield {div:.1f}%")

        ## Technicals
        cur, sma50, sma200, rsi = t.get('current_price',0), t.get('sma_50',0), t.get('sma_200',0), t.get('rsi',50)
        if cur > sma50 > sma200: tech += 17; tech_r.append("Strong uptrend (price>SMA50>SMA200).")
        if cur < sma50 < sma200: tech -= 17; tech_r.append("Downtrend (price<SMA50<SMA200).")
        if rsi < 25: tech += 13; tech_r.append(f"Deeply oversold RSI {rsi:.1f}")
        if rsi > 75: tech -= 13; tech_r.append(f"Overbought RSI {rsi:.1f}")
        macd, macd_signal, macd_hist = t.get('macd',0), t.get('macd_signal',0), t.get('macd_hist',0)
        if macd > macd_signal and macd_hist > 0: tech += 11; tech_r.append("Bullish MACD crossover")
        if macd < macd_signal and macd_hist < 0: tech -= 11; tech_r.append("Bearish MACD crossover")
        volr = t.get('volume_today',0)/t.get('volume_avg_20d',1)
        if volr > 1.8: tech += 7; tech_r.append(f"Volume spike ({volr:.1f}x avg)")
        elif volr < 0.6: tech -= 7; tech_r.append("Low traded volume")
        dist_52w_low, dist_52w_high = t.get('distance_from_52w_low',100), t.get('distance_from_52w_high',-100)
        if dist_52w_low < 10: tech += 8; tech_r.append("Near 52w low (potential reversal)")
        if dist_52w_high > -10: tech -= 8; tech_r.append("Near 52w high (resistance zone)")

        ## Sentiment
        senti = 50 + s.get('avg_sentiment',0)*60
        if s.get('label')=="Positive": senti += 8; senti_r.append("Positive recent news sentiment.")
        if s.get('label')=="Negative": senti -= 8; senti_r.append("Negative recent news.")
        # Risk (for demo): high beta or volatility increases penalty
        if beta and beta > 1.7: risk += 18; risk_r.append(f"High beta {beta:.2f}")
        if beta and beta < 0.7: risk -= 6; risk_r.append("Low beta")
        # Dynamic confidence and tighter thresholds
        overall_score = (fund*0.41 + tech*0.35 + senti*0.17 + (100-risk)*0.07)

        if overall_score >= 73:
            action, conf = 'STRONG BUY', min(98, overall_score+13)
        elif overall_score >= 60:
            action, conf = 'BUY', int(82+(overall_score-60)*1.2)
        elif 54 <= overall_score < 60:
            action, conf = 'HOLD', int(67+(overall_score-54)*2)
        elif 43 <= overall_score < 54:
            action, conf = 'SELL', int(80-(overall_score-43))
        else:
            action, conf = 'STRONG SELL', int(96-(overall_score-34)*0.7)
        return {
            'symbol': symbol,
            'company_name': cname or symbol,
            'current_price': cur,
            'action': action,
            'confidence': int(conf),
            'overall_score': int(overall_score),
            'fundamental_reasons': fund_r[:5],
            'technical_reasons': tech_r[:5],
            'sentiment_reasons': senti_r[:3],
            'risk_factors': risk_r[:2],
            'fundamentals': f,
            'technicals': t,
            'sentiment': s
        }

def create_portfolio_pie_chart(recommendations):
    df = pd.DataFrame(recommendations)
    df['Invested'] = df['current_price']
    fig = px.pie(df, values='Invested', names='company_name', title="Portfolio Allocation", hole=0.35)
    st.plotly_chart(fig, use_container_width=True)

def create_confidence_bar_chart(recommendations):
    df = pd.DataFrame(recommendations)
    fig = px.bar(df, x="company_name", y="confidence", color="action",
                 title="Confidence Level Per Stock", labels={"confidence": "Confidence (%)", "company_name": "Stock"})
    st.plotly_chart(fig, use_container_width=True)

def plot_factor_scores(recommendations):
    df = pd.DataFrame([{
        'Company': r['company_name'],
        'Fundamental': sum(i for i in [50]+[7 if 'Low P/E' in (",".join(r['fundamental_reasons'])) else 0] ),
        'Technical': sum(i for i in [50]+[7 if 'uptrend' in (",".join(r['technical_reasons'])) else 0]),
        'Sentiment': sum(i for i in [50]+[7 if 'Positive' in (",".join(r['sentiment_reasons'])) else 0])
    } for r in recommendations])
    df = df.melt(id_vars="Company", var_name="Factor", value_name="Score")
    fig = px.bar(df, x="Company", y="Score", color="Factor", barmode="group", title="Factor Score by Stock")
    st.plotly_chart(fig, use_container_width=True)

def plot_price_and_indicators(hist, technicals, symbol):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist.index, y=hist['Close'], mode='lines', name='Close'))
    for k, n in [('sma_20', 'SMA 20'), ('sma_50', 'SMA 50'), ('sma_200', 'SMA 200')]:
        if technicals.get(k):  fig.add_trace(go.Scatter(x=hist.index, y=hist['Close'].rolling(int(k.split('_')[1])).mean(), name=n))
    fig.update_layout(title=f"{symbol} – Price with SMA overlays", xaxis_title="Date", yaxis_title="Price")
    st.plotly_chart(fig, use_container_width=True)

def display_result_card(stock):
    st.subheader(f"**{stock['company_name']}** ({stock['symbol']}) — {stock['action']} ({stock['confidence']}%)")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Current Price:** ₹{:.2f}".format(stock['current_price']))
        st.markdown("**Overall Score:** {:d}".format(stock['overall_score']))
        with st.expander("Fundamental Analysis"):
            for r in stock['fundamental_reasons']:
                st.markdown(f"- {r}")
        with st.expander("Technical Analysis"):
            for r in stock['technical_reasons']:
                st.markdown(f"- {r}")
    with col2:
        with st.expander("Sentiment & News"):
            for r in stock['sentiment_reasons']:
                st.markdown(f"- {r}")
        if stock['sentiment']['news']:
            st.markdown("**Recent News Items:**")
            for n in stock['sentiment']['news']:
                st.markdown(f"- {n['title']} (sent: {n['score']:.2f})")
        if stock['risk_factors']:
            with st.expander("Risk Factors"):
                for r in stock['risk_factors']:
                    st.markdown(f"- {r}")
    st.markdown("---")

def analyze_and_display(analyzer, symbols, names=None):
    results = []
    progress = st.progress(0)
    for i, symbol in enumerate(symbols):
        cname = names[i] if names and i < len(names) else symbol
        r = analyzer.generate_recommendation(symbol, cname)
        if r: results.append(r)
        progress.progress((i + 1) / len(symbols))
    progress.empty()
    if results:
        # Portfolio-level charts
        st.header("Portfolio Visualization")
        create_portfolio_pie_chart(results)
        create_confidence_bar_chart(results)
        plot_factor_scores(results)
        for stock in results:
            display_result_card(stock)

def main():
    st.set_page_config(page_title="FiinElevate Advanced Portfolio Analyzer", layout="wide")
    st.title("🚀 FinElevate Portfolio Analyzer — Advanced AI Recommendations")
    analyzer = EnhancedPortfolioAnalyzer()
    tab1, tab2 = st.tabs(["Manual Input / Portfolio", "Bulk CSV Upload"])
    with tab1:
        st.subheader("Manual Input (enter NSE symbols, one per line or comma)")
        user_input = st.text_area("Stocks:", value="TCS.NS\nRELIANCE.NS\nINFY.NS\nICICIBANK.NS\nKNRCON.NS", height=110)
        if st.button("Analyze Portfolio (Manual)"):
            syms = [s.strip().upper() for s in user_input.replace(',', '\n').splitlines() if s.strip()]
            analyze_and_display(analyzer, syms)
    with tab2:
        st.subheader("Upload Portfolio CSV")
        f = st.file_uploader("Portfolio CSV (.csv)", type=['csv'])
        if f:
            try:
                df = pd.read_csv(f)
                st.write("Preview:", df.head())
                if 'Symbol' not in df.columns:
                    st.error("Please ensure a 'Symbol' column in your CSV.")
                else:
                    names = df['Company Name'].tolist() if 'Company Name' in df.columns else None
                    if st.button("Analyze Portfolio (CSV)"):
                        syms = df['Symbol'].astype(str).str.upper().tolist()
                        analyze_and_display(analyzer, syms, names)
            except Exception as e:
                st.error(f"CSV processing failed: {e}")

if __name__ == "__main__":
    main()
