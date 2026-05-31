import requests
import pandas as pd
from datetime import datetime, timedelta
import time

# Finnhub 免费 API（可以直接用，或注册申请免费 key）
# 注册：https://finnhub.io/ (免费，每分钟 60 请求）

API_KEY = "d8duus1r01qhm4ahjldgd8duus1r01qhm4ahjle0"  # 公开示例 key，可能有限制

tickers = [
    'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'META', 'NVDA', 'JPM', 'V', 'JNJ',
    'WMT', 'PG', 'MA', 'HD', 'MCD', 'BA', 'INTC', 'AMD', 'PYPL', 'NFLX',
    'COST', 'ADBE', 'CRM', 'ORCL', 'INTU', 'AMAT', 'SBUX', 'UBER', 'SPOT', 'SHOP'
]

all_news = []
base_url = "https://finnhub.io/api/v1/company-news"

for ticker in tickers:
    print(f"Fetching news for {ticker}...")
    
    try:
        # 查询最近 30 天的新闻
        params = {
    'symbol': ticker,
    'from': (datetime.now() - timedelta(days=45)).strftime('%Y-%m-%d'),  # 45天前
    'to': (datetime.now() - timedelta(days=30)).strftime('%Y-%m-%d'),    # 30天前
    'token': API_KEY
}
        
        response = requests.get(base_url, params=params, timeout=10)
        
        if response.status_code == 200:
            data = response.json()
            
            for article in data:
                all_news.append({
                    'ticker': ticker,
                    'headline': article.get('headline', ''),
                    'description': article.get('summary', ''),
                    'url': article.get('url', ''),
                    'date': datetime.fromtimestamp(article.get('datetime', 0)).date(),
                    'source': article.get('source', '')
                })
            
            print(f"  ✓ Found {len(data)} articles")
        else:
            print(f"  ✗ Status {response.status_code}")
        
        time.sleep(0.2)  # 避免请求过快
    
    except Exception as e:
        print(f"  Error: {e}")

df = pd.DataFrame(all_news)

if len(df) > 0:
    print(f"\n{'='*60}")
    print(f"Successfully scraped {len(df)} news articles")
    print(f"Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"Unique tickers: {df['ticker'].nunique()}")
    
    # 清理数据
    df = df[df['headline'].str.len() > 10].copy()
    df = df.drop_duplicates(subset=['headline'], keep='first')
    
    print(f"After cleaning: {len(df)} unique articles")
    
    df.to_csv('finnhub_news.csv', index=False)
    print(f"\nSaved to: finnhub_news.csv")
    
    print("\n" + "="*60)
    print("Sample data:")
    print("="*60)
    for idx, row in df.head(10).iterrows():
        print(f"\n[{row['ticker']}] {row['date']}")
        print(f"  {row['headline'][:80]}")
        print(f"  Source: {row['source']}")

else:
    print("No news scraped. Possible reasons:")
    print("  1. API key expired or has no free tier left")
    print("  2. Internet connection issue")
    print("  3. Try registering your own free key at https://finnhub.io/")