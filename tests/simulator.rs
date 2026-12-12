#[path = "utils.rs"]
mod utils;

use crate::utils::prepare;
use fin_at::common::defaults::FORECAST_LEN;
use fin_at::common::defaults::LOOKBACK_LEN;
use fin_at::model::fin_at::FinAT;
use fin_at::simulator::core::simulate_allocations;
use fin_at::simulator::core::simulate_oracle;
use fin_at::thc_dataset::dataset::FinATDataset;
use fin_at::thc_dataset::dataset_batched::FinATBatchedDS;
use fin_at::train::config_prov::{TrainConfig, build_config};
use fin_at::train::iteration::utils::build_model;
use fin_at::train::iteration::utils::date_to_epoch_sec;
use tch::Device;
use tch::nn::VarStore;

fn build_model_fixture() -> FinAT {
    let config: TrainConfig = build_config("model");
    let var_store: VarStore = VarStore::new(Device::Cpu);

    build_model(&var_store, &config)
}

fn build_test_set() -> FinATBatchedDS {
    let dataset: FinATDataset = FinATDataset::new(
        String::from("portfolio"),
        FORECAST_LEN,
        LOOKBACK_LEN,
        date_to_epoch_sec("2023-01-01"),
        Some(date_to_epoch_sec("2025-12-31")),
        FORECAST_LEN,
        false,
        true,
    );

    FinATBatchedDS::new(dataset, 1)
}

#[test]
fn simulate_test() {
    prepare();

    let model: FinAT = build_model_fixture();
    let mut test_set: FinATBatchedDS = build_test_set();

    let oracle_ret: f64 = simulate_oracle(&mut test_set);
    let model_ret: f64 = simulate_allocations(&mut test_set, &model, Device::Cpu);

    log::info!("Oracle return: {oracle_ret}%, model return: {model_ret}%");

    assert!(oracle_ret.is_finite());
    assert!(oracle_ret > 0.0);
    assert!(model_ret.is_finite());
    assert!(model_ret > 0.0);
}
