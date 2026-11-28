use std::{sync::LazyLock, time::Duration};
use yfinance_rs::{Candle, HistoryBuilder, Interval, Range, RetryConfig, YfClient};

static CLIENT: LazyLock<YfClient> = LazyLock::new(YfClient::default);
static SUPPORTED_INTERVALS: [Interval; 1] = [Interval::D1];

pub async fn get_ticker_ohlcv(
    ticker: &str,
    interval: Interval,
) -> Result<Vec<Candle>, Box<dyn std::error::Error + Send + Sync>> {
    if ticker.is_empty() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "Ticker must not be empty",
        )
        .into());
    }
    if !SUPPORTED_INTERVALS.contains(&interval) {
        return Err(
            std::io::Error::new(std::io::ErrorKind::InvalidInput, "Unsupported interval").into(),
        );
    }

    log::info!("Downloading candles for ticker: {}.", ticker);
    let history_builder: HistoryBuilder = HistoryBuilder::new(&*CLIENT, ticker)
        .data_quality(yfinance_rs::DataQuality::Strict)
        .cache_mode(yfinance_rs::CacheMode::Use)
        .auto_adjust(true)
        .actions(false)
        .interval(interval)
        .range(Range::Max)
        .retry_policy(Some(RetryConfig {
            enabled: true,
            max_retries: 5,
            backoff: yfinance_rs::Backoff::Fixed(Duration::new(2, 0)),
            retry_on_status: vec![429, 500, 502, 503, 504, 408],
            retry_on_timeout: false,
            retry_on_connect: true,
        }))
        .strict();

    match history_builder.fetch().await {
        Ok(candle_vec) => {
            log::info!(
                "Fetched {} candles for ticker: {}.",
                candle_vec.len(),
                ticker
            );
            Ok(candle_vec)
        }
        Err(error) => return Err(error.into()),
    }
}
