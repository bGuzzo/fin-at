#[path = "utils.rs"]
mod utils;

use crate::utils::prepare;
use fin_at::data::core::{get_dataset, refresh_datasets};
use polars::frame::DataFrame;
use std::collections::HashMap;

#[test]
fn data_test() {
    prepare();

    let result: Result<(), Box<dyn std::error::Error + Send + Sync>> = refresh_datasets();
    assert!(
        result.is_ok(),
        "refresh_datasets failed: {:?}",
        result.err()
    );

    let datasets: &HashMap<String, DataFrame> = &get_dataset("portfolio").unwrap();
    assert!(
        !datasets.is_empty(),
        "datasets map must not be empty, got {} entries",
        datasets.len()
    );
}
