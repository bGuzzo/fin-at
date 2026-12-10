// Global

pub const SEED: u64 = 42;

// Training

pub const LOOKBACK_LEN: usize = 120;
pub const FORECAST_LEN: usize = 45;

pub const LEARNING_RATE: f64 = 3.0e-5;
pub const WEIGHT_DECAY: f64 = 0.0;
pub const ADAMW_BETA_ONE: f64 = 0.9;
pub const ADAMW_BETA_TWO: f64 = 0.999;
pub const ADAMW_EPS: f64 = 1e-8;
pub const WARMUP_START_MULTIPLIER: f64 = 1e-8;
pub const WARMUP_RATIO: f64 = 0.05;
pub const GRAD_CLIP_NORM: f64 = 1.0;
pub const ADAPTIVE_MSE_POWER: f64 = 0.25;
pub const ADAPTIVE_MSE_EPSILON: f64 = 0.01;
pub const EARLY_STOPPING_PATIENCE: usize = 1;
pub const EARLY_STOPPING_MIN_DELTA: f64 = 1e-4;

// Data normalization

pub const COL_ADJ_OPEN: &str = "adj_open";
pub const COL_ADJ_CLOSE: &str = "adj_close";
pub const COL_ADJ_LOW: &str = "adj_low";
pub const COL_ADJ_HIGH: &str = "adj_high";
pub const COL_VOLUME: &str = "volume";
pub const COL_EPOCH_SEC: &str = "epoch_sec";

pub const COL_R_OPEN: &str = "r_o";
pub const COL_R_CLOSE: &str = "r_c";
pub const COL_R_HIGH: &str = "r_h";
pub const COL_R_LOW: &str = "r_l";
pub const COL_R_VOLUME: &str = "r_v";

pub const RETURN_COLUMNS: [&str; 5] =
    [COL_R_OPEN, COL_R_CLOSE, COL_R_HIGH, COL_R_LOW, COL_R_VOLUME];

pub const EPSILON: f64 = 1e-8;
