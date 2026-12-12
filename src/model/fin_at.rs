use tch::Tensor;
use tch::nn;
use tch::nn::Module;
use tch::nn::ModuleT;

use crate::model::block::FinATBlock;
use crate::model::utils::init::get_layer_norm_cfg;
use crate::model::utils::init::initialize_linear;

const OHLCV_D: i64 = 5;
const FORECAST_TOKENS: i64 = 45;
const SEQUENCE_AXIS: i64 = 1;
const BATCH_AXIS: usize = 0;

#[derive(Debug)]
pub struct FinAT {
    pub input_dim: i64,
    pub output_dim: i64,
    pub d_model: i64,
    pub depth: i64,
    pub n_heads: i64,
    pub mlp_ratio: i64,
    pub dropout: f64,
    pub max_pos_out: i64,
    // Internal fields
    history_proj: nn::Linear,
    final_ln: nn::LayerNorm,
    output_proj: nn::Linear,
    forecast_tokens: Tensor,
    core_blocks: Vec<FinATBlock>,
}

impl FinAT {
    pub fn new(
        path: &nn::Path,
        input_dim: Option<i64>,
        output_dim: Option<i64>,
        d_model: i64,
        n_heads: i64,
        mlp_ratio: i64,
        dropout: f64,
        depth: i64,
        max_pos_out: Option<i64>,
    ) -> FinAT {
        let input_dim: i64 = input_dim.unwrap_or(OHLCV_D);
        let output_dim: i64 = output_dim.unwrap_or(OHLCV_D);
        let max_pos_out: i64 = max_pos_out.unwrap_or(FORECAST_TOKENS);

        let stdev: f64 = (0.1 / d_model as f64).sqrt();
        let forecast_tokens: Tensor = path.var(
            "forecast_tokens",
            &vec![1, max_pos_out, d_model],
            nn::Init::Randn {
                mean: 0.0,
                stdev: stdev,
            },
        );

        let block_path: nn::Path = path.sub("block");
        let core_blocks: Vec<FinATBlock> = (0..depth)
            .map(|l_n: i64| {
                FinATBlock::new(
                    &block_path.sub(l_n.to_string()),
                    d_model,
                    n_heads,
                    mlp_ratio,
                    dropout,
                )
            })
            .collect();

        validate_fin_at(
            input_dim,
            output_dim,
            d_model,
            n_heads,
            mlp_ratio,
            dropout,
            depth,
            max_pos_out,
        );
        let linear_cfg: nn::LinearConfig = nn::LinearConfig::default();
        let fin_at: FinAT = FinAT {
            input_dim,
            output_dim,
            d_model,
            depth,
            n_heads,
            mlp_ratio,
            dropout,
            max_pos_out,
            history_proj: nn::linear(path.sub("history_proj"), input_dim, d_model, linear_cfg),
            final_ln: nn::layer_norm(path.sub("final_ln"), vec![d_model], get_layer_norm_cfg()),
            output_proj: nn::linear(path.sub("output_proj"), d_model, output_dim, linear_cfg),
            forecast_tokens,
            core_blocks,
        };

        fin_at.initialize_parameters();

        log::info!(
            "Initialized FinAT model: input_dim={}, output_dim={}, d_model={}, depth={}, mlp_ratio={}, dropout={}, max_pos_out={}.",
            fin_at.input_dim,
            fin_at.output_dim,
            fin_at.d_model,
            fin_at.depth,
            fin_at.mlp_ratio,
            fin_at.dropout,
            fin_at.max_pos_out
        );
        fin_at
    }

    fn initialize_parameters(&self) {
        initialize_linear(&self.history_proj);
        initialize_linear(&self.output_proj);
    }

    /// Input:  [batch, history, input_dim]
    /// Output: [batch, max_pos_out, output_dim]
    pub fn forward_forecast(&self, xs: &Tensor, train: bool) -> Tensor {
        // No checks here for efficiency.

        let history_length: i64 = xs.size()[SEQUENCE_AXIS as usize];
        let tokens: Tensor = self.build_tokens(xs);
        let encoded: Tensor = self.run_blocks(&tokens, train);

        // [batch, max_pos_out, d_model]
        let forecast: Tensor = encoded.slice(SEQUENCE_AXIS, Some(history_length), None, 1);

        self.output_proj.forward(&self.final_ln.forward(&forecast))
    }

    /// [batch, history, input_dim] -> [batch, history + max_pos_out, d_model]
    fn build_tokens(&self, xs: &Tensor) -> Tensor {
        let batch: i64 = xs.size()[BATCH_AXIS];
        let history: Tensor = self.history_proj.forward(xs);

        // [batch, max_pos_out, d_model]
        let forecast: Tensor = self
            .forecast_tokens
            .expand([batch, self.max_pos_out, self.d_model], false);

        Tensor::cat(&[history, forecast], SEQUENCE_AXIS as i64)
    }

    fn run_blocks(&self, tokens: &Tensor, train: bool) -> Tensor {
        let mut encoded: Tensor = tokens.shallow_clone();

        for block in &self.core_blocks {
            encoded = block.forward_t(&encoded, train);
        }

        encoded
    }
}

impl ModuleT for FinAT {
    fn forward_t(&self, xs: &Tensor, train: bool) -> Tensor {
        self.forward_forecast(xs, train)
    }
}

fn validate_fin_at(
    input_dim: i64,
    output_dim: i64,
    d_model: i64,
    n_heads: i64,
    mlp_ratio: i64,
    dropout: f64,
    depth: i64,
    max_pos_out: i64,
) {
    assert!(input_dim > 0);
    assert!(output_dim > 0);
    assert!(d_model > 0);
    assert!(n_heads > 0);
    assert!(mlp_ratio > 0);
    assert!(dropout >= 0.0);
    assert!(depth > 0);
    assert!(max_pos_out > 0);
}
