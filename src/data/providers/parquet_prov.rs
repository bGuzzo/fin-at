use polars::prelude::*;
use std::fs;
use std::fs::File;
use std::path::{Path, PathBuf};
use yfinance_rs::{Candle, Ohlc};

use crate::common::defaults::{
    COL_ADJ_CLOSE, COL_ADJ_HIGH, COL_ADJ_LOW, COL_ADJ_OPEN, COL_EPOCH_SEC, COL_VOLUME,
    SECONDS_PER_DAY,
};

pub fn delete_history(data_root: &str) -> std::io::Result<()> {
    let d_path: &Path = Path::new(data_root);

    if d_path.exists() {
        log::warn!("Deleting previous history");
        fs::remove_dir_all(&d_path)?;
        log::warn!("Deleted folder: {:?}", d_path);
    }

    Ok(())
}

pub fn save_ohlcv(
    candle_vect: &Vec<Candle>,
    ticker_str: &String,
    interval_str: &String,
    data_root: &str,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let d_path: PathBuf = check_foler(interval_str, data_root)?;
    let f_path: PathBuf = d_path.join(format!("{}{}", ticker_str, ".parquet"));

    let mut ticker_df: DataFrame = build_df(candle_vect, ticker_str)?;

    let mut file = File::create(&f_path)?;
    log::info!("Created parquet file: {:?}", f_path);

    ParquetWriter::new(&mut file).finish(&mut ticker_df)?;
    Ok(())
}

fn build_df(candle_vect: &Vec<Candle>, ticker_str: &String) -> PolarsResult<DataFrame> {
    let mut adj_open_vect: Vec<f64> = Vec::new();
    let mut adj_close_vect: Vec<f64> = Vec::new();
    let mut adj_low_vect: Vec<f64> = Vec::new();
    let mut adj_high_vect: Vec<f64> = Vec::new();
    let mut volume: Vec<f64> = Vec::new();
    let mut epoch_sec_vect: Vec<i64> = Vec::new();

    for candle_obj in candle_vect {
        let ohlc: &Ohlc = &candle_obj.ohlc;
        adj_open_vect.push(ohlc.open.as_decimal().as_f64());
        adj_close_vect.push(ohlc.close.as_decimal().as_f64());
        adj_low_vect.push(ohlc.low.as_decimal().as_f64());
        adj_high_vect.push(ohlc.high.as_decimal().as_f64());
        let epoch_sec: i64 = candle_obj.ts.timestamp();
        epoch_sec_vect.push(epoch_sec.div_euclid(SECONDS_PER_DAY) * SECONDS_PER_DAY);
        volume.push(
            candle_obj
                .volume
                .as_ref()
                .map(|value| value.as_decimal().as_f64())
                .unwrap_or(0.0),
        );
    }

    let df_len: usize = adj_close_vect.len();

    let mut ticker_df: DataFrame = match DataFrame::new(
        df_len,
        vec![
            Column::new(COL_ADJ_OPEN.into(), adj_open_vect),
            Column::new(COL_ADJ_CLOSE.into(), adj_close_vect),
            Column::new(COL_ADJ_LOW.into(), adj_low_vect),
            Column::new(COL_ADJ_HIGH.into(), adj_high_vect),
            Column::new(COL_VOLUME.into(), volume),
            Column::new(COL_EPOCH_SEC.into(), epoch_sec_vect),
        ],
    ) {
        Ok(df) => {
            log::info!(
                "Created DataFrame for ticker: {}, len: {}",
                ticker_str,
                df_len
            );
            df
        }
        Err(error) => return Err(error.into()),
    };

    ticker_df = ticker_df.sort(
        [COL_EPOCH_SEC],
        SortMultipleOptions::new().with_order_descending(false),
    )?;
    Ok(ticker_df)
}

fn check_foler(interval_str: &String, data_root: &str) -> std::io::Result<PathBuf> {
    let d_path: PathBuf = Path::new(data_root).join(interval_str);

    if !d_path.exists() {
        log::info!("Created folder: {:?}.", d_path);
        fs::create_dir_all(&d_path)?;
    }

    Ok(d_path)
}
