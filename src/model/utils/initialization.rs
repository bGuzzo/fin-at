// VIBE CODED
// TODO Review


// Weight initialization utilities, ported from the Python model.
// Ref: https://arxiv.org/html/2512.02012v2#A1

use tch::nn::VarStore;
use tch::Tensor;

const LINEAR_VARIANCE_FACTOR: f64 = 0.1;

const WEIGHT_SUFFIX: &str = ".weight";
const BIAS_SUFFIX: &str = ".bias";

const FAN_IN_AXIS: usize = 1;
const SCALAR_AXIS_LEN: usize = 1;

/// Reinitialize every linear weight and bias in the var store.
/// Weights get normal std = sqrt(0.1 / fan_in). Biases get zero.
pub fn initialize_linear(var_store: &VarStore) {
    let variables: std::collections::HashMap<String, Tensor> = var_store.variables();

    let _no_grad = tch::no_grad_guard();

    let mut weight_count: usize = 0;
    let mut bias_count: usize = 0;

    for (name, tensor) in variables {
        if name.ends_with(WEIGHT_SUFFIX) {
            initialize_weight(&name, &tensor);
            weight_count += 1;
        } else if name.ends_with(BIAS_SUFFIX) {
            initialize_bias(&name, &tensor);
            bias_count += 1;
        }
    }

    log::info!(
        "Initialized linear parameters: #weights={}, #biases={}, variance_factor={}.",
        weight_count,
        bias_count,
        LINEAR_VARIANCE_FACTOR
    );
}

/// Normal weights with std = sqrt(variance_factor / fan_in).
fn initialize_weight(name: &str, tensor: &Tensor) {
    let dimensions: Vec<i64> = tensor.size();

    if dimensions.len() <= FAN_IN_AXIS {
        log::warn!(
            "Skipped weight initialization because the tensor has no fan_in axis: name={}, dimensions={:?}.",
            name,
            dimensions
        );
        return;
    }

    let fan_in: i64 = dimensions[FAN_IN_AXIS];
    let stdev: f64 = (LINEAR_VARIANCE_FACTOR / fan_in as f64).sqrt();

    let mut target: Tensor = tensor.shallow_clone();
    let _ = target.normal_(0.0, stdev);

    log::debug!(
        "Initialized weight: name={}, fan_in={}, stdev={}.",
        name,
        fan_in,
        stdev
    );
}

/// Zero biases. The scalar shape check keeps norm weights untouched.
fn initialize_bias(name: &str, tensor: &Tensor) {
    let dimensions: Vec<i64> = tensor.size();

    if dimensions.len() != SCALAR_AXIS_LEN {
        log::warn!(
            "Skipped bias initialization because the tensor is not one dimensional: name={}, dimensions={:?}.",
            name,
            dimensions
        );
        return;
    }

    let mut target: Tensor = tensor.shallow_clone();
    let _ = target.zero_();

    log::debug!("Initialized bias to zero: name={}.", name);
}
