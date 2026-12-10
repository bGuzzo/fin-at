#[path = "utils.rs"]
mod utils;

use crate::utils::prepare;
use fin_at::train::config_prov::{TrainConfig, build_config};
use fin_at::train::iteration::core::train_loop;

#[test]
fn config_loader_test() {
    prepare();
    build_config("nano");
    build_config("large");
    build_config("proto");
}

#[test]
fn train_loop_test() {
    let mut train_config: TrainConfig = build_config("proto");
    train_config.training.training_data.train_start = "2020-01-01".to_string();
    train_config.training.training_data.train_end = "2021-12-31".to_string();
    train_config.training.max_epochs = 1;
    train_loop(&train_config);
}
