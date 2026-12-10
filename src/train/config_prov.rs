use serde::Deserialize;
use std::fs;

const CONFIG_DIR: &str = "src/training/config/";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DatasetConfig {
    pub dataset_id: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelConfig {
    pub d_model: i64,
    pub depth: i64,
    pub n_heads: i64,
    pub mlp_ratio: i64,
    pub dropout: f64,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrainingDataConfig {
    pub batch_size: usize,
    pub stride: usize,
    pub train_start: String,
    pub train_end: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TestDataConfig {
    pub test_start: String,
    pub test_end: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvaluationConfig {
    pub test_mse: bool,
    pub test_profit: bool,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrainingConfig {
    pub max_epochs: usize,
    pub acc_steps: usize,
    pub training_data: TrainingDataConfig,
    pub test_data: TestDataConfig,
    pub evaluation: EvaluationConfig,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrainConfig {
    pub data: DatasetConfig,
    pub model: ModelConfig,
    pub training: TrainingConfig,
}

pub fn build_config(config_name: &str) -> TrainConfig {
    assert!(config_name == "nano" || config_name == "large");

    let config_path: String = format!("{CONFIG_DIR}{config_name}.yaml");
    let yaml_cfg: String = fs::read_to_string(&config_path).unwrap();
    let config: TrainConfig = serde_saphyr::from_str(&yaml_cfg).unwrap();

    assert!(config.training.training_data.batch_size > 0);
    assert!(config.training.training_data.stride > 0);
    assert!(config.training.max_epochs > 0);
    assert!(config.training.acc_steps > 0);
    assert!(config.model.d_model > 0);
    assert!(config.model.depth > 0);
    assert!(config.model.n_heads > 0);
    assert!(config.model.mlp_ratio > 0);

    log::info!("Loaded train cofnig: {:?}", config);
    config
}
