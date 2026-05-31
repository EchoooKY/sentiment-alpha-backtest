# Financial News Sentiment Analysis & Quantitative Backtesting

## Overview

An end-to-end quantitative equity pipeline that leverages NLP sentiment analysis on financial news to construct predictive trading signals.

## Project Structure

- `scrape_finnhub_news.py` - Scrapes financial news from Finnhub API
- `full_pipeline_fixed.py` - Main pipeline: sentiment analysis → factor construction → backtesting
- `finnhub_news.csv` - Raw news data (4,445 articles across 30 stocks)
- `daily_sentiment_clean.csv` - Processed daily sentiment factors
- `backtest_results.csv` - Strategy backtest results
- `sentiment_analysis.db` - SQLite database with results
- `backtest_results.png` - Visualization charts

## Key Results

| Metric | Value |
|--------|-------|
| Articles Analyzed | 4,445 |
| Unique Stocks | 30 |
| Mean Sentiment Score | 0.1356 |
| Spearman IC | -0.0174 |
| Annualized Sharpe Ratio | -1.76 |
| Cumulative Return | -1.75% |
| Maximum Drawdown | -2.65% |
| Win Rate | 35.29% |

## Tech Stack

- **Data Collection**: Finnhub API, Requests
- **NLP**: FinBERT (ProsusAI/finbert), Transformers
- **Data Processing**: Pandas, NumPy
- **Backtesting**: Custom implementation
- **Database**: SQLite
- **Visualization**: Matplotlib, Seaborn
- **Statistics**: SciPy (Spearman correlation)

## Pipeline Overview

1. **Data Scraping**: Fetch 4,445+ financial news articles via Finnhub API
2. **Sentiment Analysis**: Apply FinBERT for domain-specific sentiment classification
3. **Factor Construction**: Aggregate daily sentiment scores by ticker
4. **Stock Price Fetching**: Download historical prices via yfinance
5. **Backtesting**: Implement long-short strategy (top 33% vs bottom 33% sentiment)
6. **Performance Metrics**: Calculate IC, Sharpe Ratio, cumulative returns
7. **Database Storage**: Store results in SQLite for querying

## Installation

```bash
pip install yfinance pandas numpy transformers scipy matplotlib seaborn requests
```

## Usage

### 1. Scrape News Data
```bash
python scrape_finnhub_news.py
```

### 2. Run Full Pipeline
```bash
python full_pipeline_fixed.py
```

This will generate:
- `daily_sentiment_clean.csv`
- `backtest_results.csv`
- `sentiment_analysis.db`
- `backtest_results.png`

## Key Findings

- **Sentiment Distribution**: Mean sentiment of 0.1356 indicates slightly bullish bias in the analyzed period
- **Factor Strength**: IC of -0.0174 suggests weak correlation between sentiment and future returns in this 17-day window
- **Strategy Performance**: Long-short strategy showed limited alpha; highlights importance of longer backtesting periods and more sophisticated factor engineering
- **Data Quality**: 4,445 unique articles across 30 major S&P 500 stocks provides robust sentiment coverage

## Future Improvements

1. Extend backtesting period to 1+ years for statistical robustness
2. Implement multi-factor models combining sentiment with other signals (price momentum, fundamentals)
3. Add sector-level sentiment analysis
4. Optimize long/short thresholds using machine learning
5. Incorporate event detection (earnings, M&A, regulatory events)
6. Deploy real-time monitoring system

## Learnings

This project demonstrates:
- **NLP Application**: Domain-specific transformer models for financial text
- **Quantitative Metrics**: IC and Sharpe Ratio calculation and interpretation
- **Backtesting Methodology**: Proper walk-forward testing and survivorship bias avoidance
- **Data Engineering**: Web scraping, data cleaning, database management (SQL)
- **Python Stack**: Pandas, NumPy, scikit-learn workflow

## Limitations

- **Short Backtest Period**: 17 trading days insufficient for statistical significance
- **Simple Strategy**: Basic percentile-based long/short; more sophisticated approaches recommended
- **Data Availability**: Historical news data limited; production system would require 2+ years

## Author

Keyan Mao

## License

MIT
