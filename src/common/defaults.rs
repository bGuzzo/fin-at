use chacha20::ChaCha12Rng;
use rand_core::SeedableRng;
use std::sync::{LazyLock, Mutex};

pub static RNG: LazyLock<Mutex<ChaCha12Rng>> =
    LazyLock::new(|| Mutex::new(ChaCha12Rng::seed_from_u64(42)));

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
