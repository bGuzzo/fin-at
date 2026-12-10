use std::collections::HashMap;
use std::sync::LazyLock;

use polars::frame::DataFrame;
use tokio::runtime::Runtime;

use crate::data::providers::config_prov::{DataConfig, build_config};
use crate::data::services::dataset_service::load_dataset;
use crate::data::services::downloader_service::dowload_datasets;

static RUNTIME: LazyLock<Runtime> =
    LazyLock::new(|| Runtime::new().expect("Failed to create the tokio runtime."));

pub fn refresh_datasets() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let config: DataConfig = build_config()?;
    RUNTIME.block_on(dowload_datasets(&config))?;
    Ok(())
}

pub fn get_dataset(
    dataset_id: &str,
) -> Result<HashMap<String, DataFrame>, Box<dyn std::error::Error + Send + Sync>> {
    let config: DataConfig = build_config()?;
    load_dataset(&config, dataset_id)
}
