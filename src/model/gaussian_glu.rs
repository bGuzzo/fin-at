use tch::Tensor;
use tch::nn;
use tch::nn::ModuleT;

use crate::model::utils::init::initialize_linear;

const SIGMA_EPS: f64 = 0.1;

#[derive(Debug)]
pub struct GaussianGlu {
    w_gate: nn::Linear,
    x_proj: nn::Linear,
    mu_proj: nn::Linear,
    sigma_proj: nn::Linear,
    out_proj: nn::Linear,
    dropout: f64,
}

impl GaussianGlu {
    pub fn new(path: &nn::Path, d_model: i64, h_dim: i64, dropout: f64) -> Self {
        let up_cfg: nn::LinearConfig = nn::LinearConfig::default();
        let down_cfg: nn::LinearConfig = nn::LinearConfig::default();

        let layer: GaussianGlu = GaussianGlu {
            w_gate: nn::linear(path.sub("w_gate"), d_model, h_dim, up_cfg),
            x_proj: nn::linear(path.sub("x_proj"), d_model, h_dim, up_cfg),
            mu_proj: nn::linear(path.sub("mu_proj"), d_model, h_dim, up_cfg),
            sigma_proj: nn::linear(path.sub("sigma_proj"), d_model, h_dim, up_cfg),
            out_proj: nn::linear(path.sub("out_proj"), h_dim, d_model, down_cfg),
            dropout,
        };

        layer.initialize_parameters();
        layer
    }

    fn initialize_parameters(&self) {
        initialize_linear(&self.w_gate);
        initialize_linear(&self.x_proj);
        initialize_linear(&self.mu_proj);
        initialize_linear(&self.sigma_proj);
        initialize_linear(&self.out_proj);

        log::info!(
            "Initialized Gaussian GLU layer: d_model={}, h_dim={}, dropout={}.",
            self.w_gate.ws.size()[1],
            self.w_gate.ws.size()[0],
            self.dropout
        );
    }
}

fn normal_cdf(x: &Tensor, mu: &Tensor, sigma: &Tensor) -> Tensor {
    let standardized: Tensor = (x - mu) / (sigma * std::f64::consts::SQRT_2);
    (standardized.erf() + 1.0) * 0.5
}

impl ModuleT for GaussianGlu {
    fn forward_t(&self, xs: &Tensor, train: bool) -> Tensor {
        let xw_gate: Tensor = self.w_gate.forward_t(xs, train);
        let xw_arg: Tensor = self.x_proj.forward_t(xs, train);

        let mu_arg: Tensor = self.mu_proj.forward_t(xs, train);
        // TODO Try after the port is verified: sigma = sigma_proj(x).exp().
        let sigma_arg: Tensor = self.sigma_proj.forward_t(xs, train).softplus() + SIGMA_EPS;

        let gaus_glu_out: Tensor = &xw_arg * normal_cdf(&xw_arg, &mu_arg, &sigma_arg);
        let gate_out: Tensor = &xw_gate * gaus_glu_out;

        let projected: Tensor = self.out_proj.forward_t(&gate_out, train);
        projected.dropout(self.dropout, train)
    }
}
