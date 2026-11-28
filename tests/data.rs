use fin_at::data::data::{get_datasets, refresh_datasets};
use polars::frame::DataFrame;
use std::collections::HashMap;

#[test]
fn data_test() {
    env_logger::init();

    let result: Result<(), Box<dyn std::error::Error + Send + Sync>> = refresh_datasets();
    assert!(
        result.is_ok(),
        "refresh_datasets failed: {:?}",
        result.err()
    );

    let datasets_res: Result<
        HashMap<String, Vec<DataFrame>>,
        Box<dyn std::error::Error + Send + Sync>,
    > = get_datasets();
    assert!(
        datasets_res.is_ok(),
        "refresh_datasets failed: {:?}",
        result.err()
    );

    let datasets: HashMap<String, Vec<DataFrame>> = datasets_res.unwrap();
    assert!(
        !datasets.is_empty(),
        "datasets map must not be empty, got {} entries",
        datasets.len()
    );
}
