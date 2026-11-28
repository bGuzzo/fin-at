mod providers;
mod services;

use crate::providers::config_prov::build_config;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    env_logger::init();
    log::info!("Main started");
    let config = build_config()?;
    log::info!("Loaded config: {:?}", config);

    // providers::yfinace_prov::get_ticker_ohlcv("AAPL", Interval::D1).await;
    services::downloader_service::dowload_datasets(&config).await?;
    Ok(())
}
