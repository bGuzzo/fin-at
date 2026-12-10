use std::env;

use fin_at::train::config_prov::build_config;
use fin_at::train::config_prov::TrainConfig;

fn main() {
    env_logger::init();

    let config_name: String = env::args().nth(1).unwrap();
    let config: TrainConfig = build_config(&config_name);
}
