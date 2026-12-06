use crate::common::defaults::COL_EPOCH_SEC;
use crate::data::providers::config_prov::{DataConfig, Dataset};
use polars::frame::DataFrame;
use polars::prelude::*;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::path::PathBuf;

fn validate_dataset<'config>(
    config: &'config DataConfig,
    dataset_id: &str,
) -> Result<&'config Dataset, Box<dyn std::error::Error + Send + Sync>> {
    let dataset_obj: &Dataset = config
        .datasets
        .iter()
        .find(|dataset_obj| dataset_obj.id == dataset_id)
        .ok_or_else(|| format!("Dataset ID {dataset_id} not found in config"))?;

    if dataset_obj.tickers.is_empty() {
        return Err(format!("Dataset ID {dataset_id} has no tickers").into());
    }

    if !Path::new(&config.data_root).exists() {
        return Err(format!(
            "Folder {:?} does not exist, consider downloading the data first",
            config.data_root
        )
        .into());
    }

    Ok(dataset_obj)
}

pub fn load_dataset(
    config: &DataConfig,
    dataset_id: &str,
) -> Result<HashMap<String, DataFrame>, Box<dyn std::error::Error + Send + Sync>> {
    log::info!("Reading dataset");

    let dataset_obj: &Dataset = validate_dataset(config, dataset_id)?;
    let data_root_str: &String = &config.data_root;
    let interval_str: &String = &dataset_obj.interval;
    let d_path: PathBuf = Path::new(data_root_str).join(interval_str);
    let mut df_map: HashMap<String, DataFrame> = HashMap::new();

    for ticker_str in &dataset_obj.tickers {
        let f_path: PathBuf = d_path.join(format!("{}{}", ticker_str, ".parquet"));
        log::info!("Loading file: {:?}", f_path);

        let pqt_f: File = std::fs::File::open(&f_path)?;
        let df: DataFrame = ParquetReader::new(pqt_f)
            .finish()?
            .sort([COL_EPOCH_SEC], SortMultipleOptions::new())?;
        df_map.insert(String::from(ticker_str), df);
        log::info!(
            "Loaded DF for dataset ID: {}, ticker: {}, interval: {}, path: {:?}",
            dataset_id,
            ticker_str,
            interval_str,
            &f_path
        );
    }

    log::info!("Loaded dataset {dataset_id}. Tickers: {:?}", df_map.keys());
    Ok(df_map)
}
