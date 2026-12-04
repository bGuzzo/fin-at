use tch::Tensor;
use tch::nn;
use tch::nn::Module;
use tch::nn::ModuleT;

use crate::model::utils::init::get_layer_norm_cfg;
use crate::model::utils::init::initialize_linear;
use crate::model::utils::rotary::apply_rotary;

const HEAD_TRANSPOSE_FIRST: i64 = 1;
const HEAD_TRANSPOSE_SECOND: i64 = 2;
const LAST_AXIS: i64 = -1;
const SEQUENCE_AXIS: i64 = 1;

/// Multi-head self-attention with LayerNorm on the query and key heads.
/// The score scale is a learned scalar, not the fixed 1 / sqrt(d_k).
/// Ref: https://arxiv.org/abs/1607.06450
#[derive(Debug)]
pub struct LayerNormAttn {
    q_proj: nn::Linear,
    k_proj: nn::Linear,
    v_proj: nn::Linear,
    out_proj: nn::Linear,
    q_norm: nn::LayerNorm,
    k_norm: nn::LayerNorm,
    g: Tensor,
    n_heads: i64,
    d_k: i64,
    dropout: f64,
}

impl LayerNormAttn {
    pub fn new(path: &nn::Path, d_model: i64, n_heads: i64, dropout: f64) -> Self {
        validate_settings(d_model, n_heads);

        let d_k: i64 = d_model / n_heads;
        let linear_cfg: nn::LinearConfig = nn::LinearConfig::default();
        let initial_g: f64 = 1.0 / (d_k as f64).sqrt();

        let layer: LayerNormAttn = LayerNormAttn {
            q_proj: nn::linear(path.sub("q_proj"), d_model, d_model, linear_cfg),
            k_proj: nn::linear(path.sub("k_proj"), d_model, d_model, linear_cfg),
            v_proj: nn::linear(path.sub("v_proj"), d_model, d_model, linear_cfg),
            out_proj: nn::linear(path.sub("out_proj"), d_model, d_model, linear_cfg),
            q_norm: nn::layer_norm(path.sub("q_norm"), vec![d_k], get_layer_norm_cfg()),
            k_norm: nn::layer_norm(path.sub("k_norm"), vec![d_k], get_layer_norm_cfg()),
            // [scalar]
            g: path.var("g", &[], nn::Init::Const(initial_g)),
            n_heads,
            d_k,
            dropout,
        };

        layer.initialize_parameters();
        layer
    }

    fn initialize_parameters(&self) {
        initialize_linear(&self.q_proj);
        initialize_linear(&self.k_proj);
        initialize_linear(&self.v_proj);
        initialize_linear(&self.out_proj);

        log::info!(
            "Initialized LayerNorm attention: n_heads={}, d_k={}, dropout={}.",
            self.n_heads,
            self.d_k,
            self.dropout
        );
    }

    /// Autoregressive self-attention over one token sequence.
    /// Input:  [batch, sequence, d_model]
    /// Output: [batch, sequence, d_model]
    pub fn forward_attn(&self, xs: &Tensor, train: bool) -> Tensor {
        // [batch, heads, sequence, d_k]
        let q: Tensor = self.split_heads(&self.q_proj.forward_t(xs, train));
        let k: Tensor = self.split_heads(&self.k_proj.forward_t(xs, train));
        let v: Tensor = self.split_heads(&self.v_proj.forward_t(xs, train));

        // [batch, heads, sequence, d_k]
        let q_normed: Tensor = self.q_norm.forward(&q);
        let k_normed: Tensor = self.k_norm.forward(&k);
        let q_rotated: Tensor = apply_rotary(&q_normed);
        let k_rotated: Tensor = apply_rotary(&k_normed);

        // [batch, heads, sequence, sequence]
        let scores: Tensor = q_rotated.matmul(&k_rotated.transpose(-2, LAST_AXIS)) * &self.g;
        let masked_scores: Tensor = apply_causal_mask(&scores);
        let weights: Tensor = masked_scores.softmax(LAST_AXIS, None);
        let weights_dropped: Tensor = weights.dropout(self.dropout, train);

        // [batch, heads, sequence, d_k]
        let context: Tensor = weights_dropped.matmul(&v);

        // [batch, sequence, d_model]
        let merged: Tensor = self.merge_heads(&context);
        let projected: Tensor = self.out_proj.forward_t(&merged, train);

        projected.dropout(self.dropout, train)
    }

    /// [batch, sequence, d_model] -> [batch, heads, sequence, d_k]
    fn split_heads(&self, xs: &Tensor) -> Tensor {
        let batch: i64 = xs.size()[0];
        let sequence: i64 = xs.size()[SEQUENCE_AXIS as usize];

        xs.reshape([batch, sequence, self.n_heads, self.d_k])
            .transpose(HEAD_TRANSPOSE_FIRST, HEAD_TRANSPOSE_SECOND)
    }

    /// [batch, heads, sequence, d_k] -> [batch, sequence, d_model]
    fn merge_heads(&self, xs: &Tensor) -> Tensor {
        let batch: i64 = xs.size()[0];
        let sequence: i64 = xs.size()[HEAD_TRANSPOSE_SECOND as usize];

        xs.transpose(HEAD_TRANSPOSE_FIRST, HEAD_TRANSPOSE_SECOND)
            .contiguous()
            .reshape([batch, sequence, self.n_heads * self.d_k])
    }
}

impl ModuleT for LayerNormAttn {
    fn forward_t(&self, xs: &Tensor, train: bool) -> Tensor {
        self.forward_attn(xs, train)
    }
}

/// Reject head splits that cannot produce a valid rotary rotation.
fn validate_settings(d_model: i64, n_heads: i64) {
    assert!(d_model > 0, "d_model must be positive.");
    assert!(n_heads > 0, "n_heads must be positive.");
    assert!(
        d_model % n_heads == 0,
        "d_model must be divisible by n_heads."
    );

    let d_k: i64 = d_model / n_heads;
    assert!(
        d_k % 2 == 0,
        "d_model / n_heads must be even for rotary pairs."
    );
}

/// Block every future key. Scores of shape [batch, heads, sequence, sequence] keep the diagonal.
fn apply_causal_mask(scores: &Tensor) -> Tensor {
    let sequence_len: i64 = scores.size()[HEAD_TRANSPOSE_SECOND as usize];

    // [sequence, sequence]
    let mask: Tensor = Tensor::ones(
        [sequence_len, sequence_len],
        (tch::Kind::Bool, scores.device()),
    )
    .triu(1);

    // [batch, heads, sequence, sequence]
    scores.masked_fill(&mask.unsqueeze(0).unsqueeze(0), f64::NEG_INFINITY)
}
