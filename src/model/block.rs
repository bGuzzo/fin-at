use tch::Tensor;
use tch::nn;
use tch::nn::Module;
use tch::nn::ModuleT;

use crate::model::gaussian_glu::GaussianGlu;
use crate::model::norm_att::LayerNormAttn;
use crate::model::utils::init::get_layer_norm_cfg;

#[derive(Debug)]
pub struct FinATBlock {
    d_model: i64,
    n_heads: i64,
    mlp_ratio: i64,
    dropout: f64,
    ln1: nn::LayerNorm,
    ln2: nn::LayerNorm,
    self_attn: LayerNormAttn,
    ffn: GaussianGlu,
    // Linear block inizialization
    // https://arxiv.org/pdf/2512.02012
    self_att_gate: Tensor,
    ffn_gate: Tensor,
}

impl FinATBlock {
    pub fn new(
        path: &nn::Path,
        d_model: i64,
        n_heads: i64,
        mlp_ratio: i64,
        dropout: f64,
    ) -> FinATBlock {
        let block: FinATBlock = FinATBlock {
            d_model: d_model,
            n_heads: n_heads,
            mlp_ratio: mlp_ratio,
            dropout: dropout,
            ln1: nn::layer_norm(path.sub("ln1"), vec![d_model], get_layer_norm_cfg()),
            ln2: nn::layer_norm(path.sub("ln2"), vec![d_model], get_layer_norm_cfg()),
            self_attn: LayerNormAttn::new(&path.sub("self_att"), d_model, n_heads, dropout),
            ffn: GaussianGlu::new(&path.sub("ffn"), d_model, d_model * mlp_ratio, dropout),
            self_att_gate: path.zeros("self_att_gate", &vec![d_model]),
            ffn_gate: path.zeros("ffn_gate", &vec![d_model]),
        };

        log::info!(
            "Inizialized FinATBlock: d_model={}, n_heads={}, mlp_ratio={}, dropout={}",
            block.d_model,
            block.n_heads,
            block.mlp_ratio,
            block.dropout
        );

        block
    }

    pub fn forward_block(&self, xs: &Tensor, train: bool) -> Tensor {
        self.validate_inputs(xs);

        let xs_norm: Tensor = self.ln1.forward(xs);
        let xs_attn: Tensor = self.self_attn.forward_t(&xs_norm, train);
        let xs_attn_gated: Tensor = xs + &self.self_att_gate * xs_attn;

        let xs_attn_gated_norm: Tensor = self.ln2.forward(&xs_attn_gated);
        let xs_ffn: Tensor = self.ffn.forward_t(&xs_attn_gated_norm, train);
        xs_attn_gated + &self.ffn_gate * xs_ffn
    }

    /// Reject token tensors that do not carry [batch, sequence, d_model].
    fn validate_inputs(&self, xs: &Tensor) {
        assert!(
            xs.dim() == 3,
            "Block tokens need batch, sequence, and model dimensions."
        );
        assert!(
            xs.size()[2] == self.d_model,
            "Block token width must equal d_model."
        );
    }
}

impl ModuleT for FinATBlock {
    fn forward_t(&self, xs: &Tensor, train: bool) -> Tensor {
        self.forward_block(xs, train)
    }
}
