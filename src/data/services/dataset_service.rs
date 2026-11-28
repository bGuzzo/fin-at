use crate::data::providers::config_prov::DataConfig;
use polars::frame::DataFrame;
use polars::prelude::*;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::path::PathBuf;

pub fn load_datasets(
    config: &DataConfig,
) -> Result<HashMap<String, Vec<DataFrame>>, Box<dyn std::error::Error + Send + Sync>> {
    log::info!("Reading dataset");
    let data_root_str: &String = &config.data_root;
    let mut dataset_map: HashMap<String, Vec<DataFrame>> = HashMap::new();

    let data_root = Path::new(&data_root_str);
    if !data_root.exists() {
        return Err(format!(
            "Folder {:?} does not exist, consider downloading the data first",
            data_root
        )
        .into());
    }

    for dataset_obj in &config.datasets {
        let dataset_id: &String = &dataset_obj.id;
        let interval_str: &String = &dataset_obj.interval;
        let d_path: PathBuf = Path::new(data_root_str).join(interval_str);

        // Load all DataFrame in memory, use lazy frame if it's too much
        let mut df_vec: Vec<DataFrame> = Vec::new();
        for ticker_str in &dataset_obj.tickers {
            let f_path: PathBuf = d_path.join(format!("{}{}", ticker_str, ".parquet"));
            let pqt_f: File = std::fs::File::open(&f_path)?;
            let df: DataFrame = ParquetReader::new(pqt_f).finish()?;
            df_vec.push(df);
            log::info!(
                "Loaded DF for dataset ID: {}, ticker: {}, interval: {}, path: {:?}",
                dataset_id,
                ticker_str,
                interval_str,
                &f_path
            );
        }

        dataset_map.insert(String::from(dataset_id), df_vec);
        log::info!(
            "Loaded number of datasets: {}. Keys: {:?}",
            dataset_map.len(),
            dataset_map.keys()
        );
    }

    Ok(dataset_map)
}
