use crate::data::providers::config_prov::DataConfig;
use crate::data::providers::parquet_prov::delete_history;
use crate::data::providers::parquet_prov::save_ohlcv;
use crate::data::providers::yfinace_prov::get_ticker_ohlcv;
use std::collections::HashSet;
use std::str::FromStr;
use tokio::task::{self, JoinHandle};
use yfinance_rs::{Candle, Interval};

pub async fn dowload_datasets(
    config: &DataConfig,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let tickers: HashSet<(String, String)> = get_all_ticketrs(config);
    let mut tasks: Vec<JoinHandle<Result<(), Box<dyn std::error::Error + Send + Sync>>>> =
        Vec::new();

    let mut data_root: String = config.data_root.clone();
    delete_history(&data_root)?;

    log::info!(
        "Created fetching tasks for number of ticker/interval pairs: {}",
        tickers.len()
    );
    for ticker_pair in tickers {
        data_root = config.data_root.clone();
        let task_future: JoinHandle<Result<(), Box<dyn std::error::Error + Send + Sync>>> =
            task::spawn(async move {
                fetch_and_store_ticker(
                    &String::from(ticker_pair.0),
                    &String::from(ticker_pair.1),
                    &data_root,
                )
                .await
            });
        tasks.push(task_future);
    }

    log::info!("Joining tasks.");
    for res_obj in tasks {
        res_obj.await??;
    }
    log::info!("All fetching tasks completed successfully.");
    Ok(())
}

fn get_all_ticketrs(config: &DataConfig) -> HashSet<(String, String)> {
    let loaded_config: &DataConfig = config;
    let mut tickers_set: HashSet<(String, String)> = HashSet::new();

    for dataset in &loaded_config.datasets {
        let dataset_interval: &String = &dataset.interval;
        let dataset_tickers: &Vec<String> = &dataset.tickers;

        for ticker in dataset_tickers {
            tickers_set.insert((String::from(ticker), String::from(dataset_interval)));
        }
    }

    log::info!("Loaded tickers set: {:?}", tickers_set);
    tickers_set
}

async fn fetch_and_store_ticker(
    ticker_str: &String,
    interval_str: &String,
    data_root: &String,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    log::info!(
        "Downloading ticker/interval pair: ({}, {})",
        ticker_str,
        interval_str
    );

    let interval: Interval = Interval::from_str(interval_str)?;

    let candles: Vec<Candle> = get_ticker_ohlcv(ticker_str, interval).await?;
    save_ohlcv(&candles, ticker_str, interval_str, data_root)?;
    Ok(())
}
