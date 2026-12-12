use chrono::NaiveDate;
use tch::Device;
use tch::Kind;
use tch::Tensor;
use tch::nn;
use tch::nn::ModuleT;
use tch::nn::OptimizerConfig;

use crate::common::defaults::ADAMW_BETA_ONE;
use crate::common::defaults::ADAMW_BETA_TWO;
use crate::common::defaults::ADAMW_EPS;
use crate::common::defaults::ADAPTIVE_MSE_EPSILON;
use crate::common::defaults::ADAPTIVE_MSE_POWER;
use crate::common::defaults::FORECAST_LEN;
use crate::common::defaults::LEARNING_RATE;
use crate::common::defaults::LOOKBACK_LEN;
use crate::common::defaults::WEIGHT_DECAY;
use crate::model::fin_at::FinAT;
use crate::thc_dataset::dataset::FinATDataset;
use crate::thc_dataset::dataset_batched::FinATBatchedDS;
use crate::thc_dataset::dataset_batched::WindowBatch;
use crate::train::config_prov::TestDataConfig;
use crate::train::config_prov::TrainConfig;
use crate::train::config_prov::TrainingDataConfig;

pub fn accumulation_step(
    dataset: &mut FinATBatchedDS,
    model: &FinAT,
    curr_acc_steps: usize,
    device: Device,
) -> (f64, f64) {
    let mut adapted_loss: f64 = 0.0;
    let mut raw_loss: f64 = 0.0;

    for _ in 0..curr_acc_steps {
        let batch: WindowBatch = dataset.next_norm_wind_batched();
        let xs: Tensor = batch.xs.to(device);
        let ys: Tensor = batch.ys.to(device);

        let (objective, raw_mse): (Tensor, Tensor) = adaptive_mse(&model.forward_t(&xs, true), &ys);
        let adapted: f64 = objective.detach().double_value(&[]);
        assert!(adapted.is_finite());

        adapted_loss += adapted;
        raw_loss += raw_mse.double_value(&[]);

        (objective / curr_acc_steps as f64).backward();
    }

    let acc_steps: f64 = curr_acc_steps as f64;
    (adapted_loss / acc_steps, raw_loss / acc_steps)
}

pub fn compute_raw_mse(prediction: &Tensor, target: &Tensor) -> (Tensor, Tensor) {
    let per_window_mse: Tensor =
        (prediction - target)
            .square()
            .mean_dim(&[1, 2][..], false, Kind::Float);
    let raw_mse: Tensor = per_window_mse.mean(Kind::Float);
    (raw_mse, per_window_mse)
}

pub fn adaptive_mse(prediction: &Tensor, target: &Tensor) -> (Tensor, Tensor) {
    assert!(prediction.size() == target.size());

    let (raw_mse, per_window_mse): (Tensor, Tensor) = compute_raw_mse(prediction, target);
    let denominator: Tensor =
        (per_window_mse.detach() + ADAPTIVE_MSE_EPSILON).pow_tensor_scalar(ADAPTIVE_MSE_POWER);
    let objective: Tensor = (&per_window_mse / &denominator).mean(Kind::Float);

    (objective, raw_mse)
}

pub fn pre_clip_norm(optimizer: &nn::Optimizer) -> f64 {
    tch::no_grad(|| {
        let grad_norms: Vec<Tensor> = optimizer
            .trainable_variables()
            .iter()
            .map(|param: &Tensor| param.grad())
            .filter(|grad: &Tensor| grad.defined())
            .map(|grad: Tensor| grad.norm())
            .collect();

        assert!(!grad_norms.is_empty());

        f64::try_from(Tensor::stack(&grad_norms, 0).norm()).unwrap()
    })
}

pub fn build_model(vs: &nn::VarStore, config: &TrainConfig) -> FinAT {
    let model: FinAT = FinAT::new(
        &vs.root(),
        None,
        None,
        config.model.d_model,
        config.model.n_heads,
        config.model.mlp_ratio,
        config.model.dropout,
        config.model.depth,
        Some(FORECAST_LEN as i64),
    );

    assert!(model.max_pos_out == FORECAST_LEN as i64);

    model
}

pub fn build_optimizer(vs: &nn::VarStore) -> nn::Optimizer {
    log::info!(
        "Building AdamW with lr={LEARNING_RATE}, B1={ADAMW_BETA_ONE}, B2={ADAMW_BETA_TWO}, WD={WEIGHT_DECAY}, eps={ADAMW_EPS}."
    );
    nn::AdamW {
        beta1: ADAMW_BETA_ONE,
        beta2: ADAMW_BETA_TWO,
        wd: WEIGHT_DECAY,
        eps: ADAMW_EPS,
        amsgrad: false,
    }
    .build(vs, LEARNING_RATE)
    .unwrap()
}

pub fn build_train_dataset(config: &TrainConfig) -> FinATBatchedDS {
    let training_data: &TrainingDataConfig = &config.training.training_data;

    let dataset: FinATDataset = FinATDataset::new(
        config.data.dataset_id.clone(),
        FORECAST_LEN,
        LOOKBACK_LEN,
        date_to_epoch_sec(&training_data.train_start),
        Some(date_to_epoch_sec(&training_data.train_end)),
        training_data.stride,
        true,
        false,
    );
    let batched: FinATBatchedDS = FinATBatchedDS::new(dataset, training_data.batch_size);

    assert!(!batched.is_empty());
    batched
}

pub fn build_test_dataset(config: &TrainConfig) -> FinATBatchedDS {
    let testing_data: &TestDataConfig = &config.training.test_data;

    let testset: FinATDataset = FinATDataset::new(
        config.data.dataset_id.clone(),
        FORECAST_LEN,
        LOOKBACK_LEN,
        date_to_epoch_sec(&testing_data.test_start),
        Some(date_to_epoch_sec(&testing_data.test_end)),
        FORECAST_LEN,
        false,
        true,
    );
    let batched: FinATBatchedDS = FinATBatchedDS::new(testset, 1);

    assert!(!batched.is_empty());
    batched
}

pub fn date_to_epoch_sec(date: &str) -> i64 {
    NaiveDate::parse_from_str(date, "%Y-%m-%d")
        .unwrap()
        .and_hms_opt(0, 0, 0)
        .unwrap()
        .and_utc()
        .timestamp()
}
