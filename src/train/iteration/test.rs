use std::path::Path;

use tch::Device;
use tch::Tensor;
use tch::nn;
use tch::nn::ModuleT;

use crate::model::fin_at::FinAT;
use crate::simulator::core::simulate_allocations;
use crate::thc_dataset::dataset_batched::FinATBatchedDS;
use crate::thc_dataset::dataset_batched::WindowBatch;
use crate::train::bundle::core::Stats;
use crate::train::bundle::core::save_best;
use crate::train::bundle::core::save_stats;
use crate::train::bundle::core::update_stats;
use crate::train::config_prov::TrainConfig;
use crate::train::iteration::utils::compute_raw_mse;

pub fn test_model(model: &FinAT, test_set: &mut FinATBatchedDS, device: Device) -> f64 {
    let mut mse_sum: f64 = 0.0;
    let mut batch_count: usize = 0;

    test_set.reset();
    tch::no_grad(|| {
        while test_set.has_next() {
            let batch: WindowBatch = test_set.next_norm_wind_batched();
            let xs: Tensor = batch.xs.to(device);
            let ys: Tensor = batch.ys.to(device);

            let prediction: Tensor = model.forward_t(&xs, false);
            let (raw_mse, _): (Tensor, Tensor) = compute_raw_mse(&prediction, &ys);
            let mse: f64 = raw_mse.double_value(&[]);
            assert!(mse.is_finite());

            mse_sum += mse;
            batch_count += 1;
        }
    });

    assert!(batch_count > 0);

    let test_mse: f64 = mse_sum / batch_count as f64;
    log::info!("Test MSE: {test_mse:.8}");

    test_mse
}

pub fn evaluate_and_save(
    model: &FinAT,
    vs: &nn::VarStore,
    test_set: &mut FinATBatchedDS,
    device: Device,
    config_name: &str,
    config: &TrainConfig,
    bundle_dir: &Path,
    stats: &mut Stats,
    best_profit: &mut f64,
    epoch: usize,
    num_epochs: usize,
    train_mse: f64,
    oracle_ret: f64,
) -> (Option<f64>, Option<f64>) {
    let mut test_mse: Option<f64> = None;
    let mut profit: Option<f64> = None;

    tch::no_grad(|| {
        if config.training.evaluation.test_mse {
            test_mse = Some(test_model(model, test_set, device));
        }

        if config.training.evaluation.simulate_portfolio {
            let model_ret: f64 = simulate_allocations(test_set, model, device);
            log::info!(
                "Epoch {epoch}/{num_epochs} portfolio return={model_ret:.8}%; oracle return={oracle_ret:.8}%."
            );
            profit = Some(model_ret);
        }
    });

    update_stats(stats, epoch, train_mse, test_mse, profit, oracle_ret);
    save_stats(bundle_dir, config_name, stats);

    if let Some(profit) = profit {
        save_best(
            bundle_dir,
            best_profit,
            vs,
            epoch,
            train_mse,
            test_mse,
            profit,
        );
    }

    (test_mse, profit)
}
