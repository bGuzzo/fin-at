use std::env;

use fin_at::train::config_prov::TrainConfig;
use fin_at::train::config_prov::build_config;
use fin_at::train::iteration::core::train_loop;

fn main() {
    env_logger::init();

    let config_name: String = env::args().nth(1).unwrap();
    let config: TrainConfig = build_config(&config_name);

    train_loop(&config_name, &config);
}
