use std::fs;
use std::path::Path;

use serde::Deserialize;

use crate::train::config_prov::TrainConfig;

#[derive(Debug, Deserialize)]
pub struct OutputYaml {
    pub model: TrainConfig,
}

pub fn load_output(checkpoint_dir: &Path) -> OutputYaml {
    let output_path = checkpoint_dir.join("output.yaml");
    let yaml_cfg: String = fs::read_to_string(&output_path).unwrap();
    let output: OutputYaml = serde_saphyr::from_str(&yaml_cfg).unwrap();

    log::info!("Loaded output file: {}.", output_path.display());

    output
}
