use tch::Device;
use tch::Tensor;
use tch::nn::ModuleT;

use crate::model::fin_at::FinAT;
use crate::thc_dataset::dataset_batched::FinATBatchedDS;
use crate::thc_dataset::dataset_batched::WindowBatch;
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
