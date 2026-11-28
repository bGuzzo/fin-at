use serde::Deserialize;
use std::fs;

const CFG_F_NAME: &str = "data.yaml";
const CFG_F_PATH: &str = const_format::concatcp!("src/data/config/", CFG_F_NAME);

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Dataset {
    // TODO remove once used
    #[warn(dead_code)]
    pub id: String,
    pub interval: String,
    pub tickers: Vec<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DataConfig {
    pub data_root: String,
    pub datasets: Vec<Dataset>,
}

pub fn build_config() -> Result<DataConfig, Box<dyn std::error::Error + Send + Sync>> {
    let yaml_cfg: String = load_yaml_cfg()?;
    let config: DataConfig = serde_saphyr::from_str(&yaml_cfg)?;

    log::info!(
        "Successfully parsed YAML file. #Datasets: {}.",
        config.datasets.len()
    );
    Ok(config)
}

fn load_yaml_cfg() -> std::io::Result<String> {
    log::info!("Loading config file: {}.", CFG_F_PATH);

    let yaml_cont: String = fs::read_to_string(CFG_F_PATH)?;

    log::info!("Loaded content from YAML file: {}.", CFG_F_NAME);
    Ok(yaml_cont)
}
