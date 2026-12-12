#[path = "utils.rs"]
mod utils;

use fin_at::train::config_prov::{TrainConfig, build_config};
use fin_at::train::iteration::core::train_loop;

#[test]
fn train_loop_test() {
    let mut train_config: TrainConfig = build_config("test");
    train_config.training.training_data.train_start = "2020-01-01".to_string();
    train_config.training.training_data.train_end = "2021-12-31".to_string();
    train_config.training.num_epochs = 1;
    train_loop("test", &train_config);
}
