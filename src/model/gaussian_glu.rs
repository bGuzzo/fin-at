// VIBE CODED
// TODO Review

use tch::nn;
use tch::nn::Module;
use tch::nn::ModuleT;
use tch::Tensor;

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

        GaussianGlu {
            w_gate: nn::linear(path.sub("w_gate"), d_model, h_dim, up_cfg),
            x_proj: nn::linear(path.sub("x_proj"), d_model, h_dim, up_cfg),
            mu_proj: nn::linear(path.sub("mu_proj"), d_model, h_dim, up_cfg),
            sigma_proj: nn::linear(path.sub("sigma_proj"), d_model, h_dim, up_cfg),
            out_proj: nn::linear(path.sub("out_proj"), h_dim, d_model, down_cfg),
            dropout,
        }
    }

    fn gate(&self, xs: &Tensor, value: &Tensor) -> Tensor {
        let mu: Tensor = self.mu_proj.forward(xs);
        let sigma: Tensor = self.sigma_proj.forward(xs).exp();

        normal_cdf(value, &mu, &sigma)
    }
}

impl ModuleT for GaussianGlu {
    fn forward_t(&self, xs: &Tensor, train: bool) -> Tensor {
        let gated_path: Tensor = self.w_gate.forward(xs);
        let value_path: Tensor = self.x_proj.forward(xs);

        let activation: Tensor = &value_path * self.gate(xs, &value_path);

        let hidden: Tensor = &gated_path * activation;
        let projected: Tensor = self.out_proj.forward(&hidden);

        projected.dropout(self.dropout, train)
    }
}

fn normal_cdf(x: &Tensor, mu: &Tensor, sigma: &Tensor) -> Tensor {
    let standardized: Tensor = (x - mu) / (sigma * std::f64::consts::SQRT_2);

    (standardized.erf() + 1.0) * 0.5
}
