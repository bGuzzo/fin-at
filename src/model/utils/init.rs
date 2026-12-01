use tch::Tensor;
use tch::nn;
use tch::nn::LayerNormConfig;

/// Use normal weights with variance 0.1 / fan_in and zero biases.
/// Ref: https://arxiv.org/html/2512.02012v2#A1
pub fn initialize_linear(linear: &nn::Linear) {
    let _no_grad = tch::no_grad_guard();

    let fan_in: i64 = linear.ws.size()[1];
    let stdev: f64 = (0.1 / fan_in as f64).sqrt();

    // [out_features, in_features]
    let mut weight: Tensor = linear.ws.shallow_clone();
    let _ = weight.normal_(0.0, stdev);

    if let Some(bias) = &linear.bs {
        // [out_features]
        let mut bias_target: Tensor = bias.shallow_clone();
        let _ = bias_target.zero_();
    }

    log::debug!(
        "Initialized linear parameters: fan_in={}, stdev={}, has_bias={}.",
        fan_in,
        stdev,
        linear.bs.is_some()
    );
}

pub fn get_layer_norm_cfg() -> LayerNormConfig {
    LayerNormConfig {
        cudnn_enabled: false,
        eps: 1e-6,
        ..Default::default()
    }
}
