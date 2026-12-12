use tch::Device;
use tch::nn;

use crate::common::defaults::GRAD_CLIP_NORM;
use crate::common::defaults::SEED;
use crate::model::fin_at::FinAT;
use crate::simulator::core::simulate_oracle;
use crate::thc_dataset::dataset_batched::FinATBatchedDS;
use crate::train::bundle::core::Stats;
use crate::train::bundle::core::create_bundle;
use crate::train::bundle::core::create_stats;
use crate::train::bundle::core::update_latest_link;
use crate::train::bundle::svg_chart::ChartPoint;
use crate::train::bundle::svg_chart::render_chart;
use crate::train::config_prov::TrainConfig;
use crate::train::iteration::test::evaluate_and_save;
use crate::train::iteration::utils::accumulation_step;
use crate::train::iteration::utils::build_model;
use crate::train::iteration::utils::build_optimizer;
use crate::train::iteration::utils::build_test_dataset;
use crate::train::iteration::utils::build_train_dataset;
use crate::train::iteration::utils::pre_clip_norm;

fn select_device() -> Device {
    if tch::utils::has_mps() {
        log::info!("Using MPS device");
        return Device::Mps;
    }

    log::warn!("MPS not available, using CPU");
    Device::Cpu
}

pub fn train_loop(config_name: &str, config: &TrainConfig) {
    let device: Device = select_device();
    tch::manual_seed(SEED as i64);

    let vs: nn::VarStore = nn::VarStore::new(device);
    let model: FinAT = build_model(&vs, config);
    let mut optimizer: nn::Optimizer = build_optimizer(&vs);
    let mut train_set: FinATBatchedDS = build_train_dataset(config);
    let mut test_set: FinATBatchedDS = build_test_dataset(config);
    let bundle_dir = create_bundle(config_name);
    let mut stats: Stats = create_stats(config);
    let mut best_profit: f64 = f64::NEG_INFINITY;
    let mut chart_points_vect: Vec<ChartPoint> = Vec::new();

    let mut oracle_ret: f64 = 0.0;
    if config.training.evaluation.simulate_portfolio {
        oracle_ret = simulate_oracle(&mut test_set);
    } else {
        log::warn!("Portfolio simulation is disabled, no checkpoint will be saved.");
    }

    let num_epochs: usize = config.training.num_epochs;
    let acc_steps: usize = config.training.acc_steps;
    let batch_count: usize = train_set.len();
    let epoch_steps: usize = batch_count.div_ceil(acc_steps);

    for epoch in 1..=num_epochs {
        train_set.reset();

        let mut consumed: usize = 0;
        let mut avg_raw_loss_accum: f64 = 0.0;
        let mut avg_adapt_loss_accum: f64 = 0.0;

        for curr_step in 1..=epoch_steps {
            // Adjusting for the last accumlation step size
            let curr_acc_steps: usize = acc_steps.min(batch_count - consumed);
            let (adapted_loss, raw_loss): (f64, f64) =
                accumulation_step(&mut train_set, &model, curr_acc_steps, device);
            let grad_norm: f64 = pre_clip_norm(&optimizer);

            optimizer.clip_grad_norm(GRAD_CLIP_NORM);
            optimizer.step();
            optimizer.zero_grad();

            avg_adapt_loss_accum += adapted_loss;
            avg_raw_loss_accum += raw_loss;
            consumed += curr_acc_steps;

            log::debug!(
                "Epoch {epoch}/{num_epochs} step {curr_step}/{epoch_steps}: loss={raw_loss:.8}; grad_norm={grad_norm:.8}; adapted_loss={adapted_loss:.10}."
            );
        }

        avg_raw_loss_accum = avg_raw_loss_accum / epoch_steps as f64;
        avg_adapt_loss_accum = avg_adapt_loss_accum / epoch_steps as f64;
        log::info!(
            "Epoch {epoch}/{num_epochs} terminated, avg_raw_loss={avg_raw_loss_accum:.8}; avg_adapt_loss={avg_adapt_loss_accum:.10}."
        );

        let (test_mse, profit): (Option<f64>, Option<f64>) = evaluate_and_save(
            &model,
            &vs,
            &mut test_set,
            device,
            config_name,
            config,
            &bundle_dir,
            &mut stats,
            &mut best_profit,
            epoch,
            num_epochs,
            avg_raw_loss_accum,
            oracle_ret,
        );
        chart_points_vect.push(ChartPoint {
            epoch,
            train_mse: avg_raw_loss_accum,
            test_mse,
            profit,
        });
    }

    let oracle_ret: Option<f64> = if config.training.evaluation.simulate_portfolio {
        Some(oracle_ret)
    } else {
        None
    };
    render_chart(
        &chart_points_vect,
        oracle_ret,
        &bundle_dir.join("training.svg"),
    );
    update_latest_link(&bundle_dir);
}
