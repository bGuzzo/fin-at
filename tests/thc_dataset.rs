#[path = "utils.rs"]
mod utils;

use crate::utils::prepare;
use chrono::NaiveDate;
use fin_at::thc_dataset::dataset::FinATDataset;
use fin_at::thc_dataset::dataset_batched::{FinATBatchedDS, WindowBatch};

use rand::RngExt;

const BATCH_SIZE: usize = 4;

#[test]
fn batched_dataset_test() {
    prepare();

    let date: NaiveDate = NaiveDate::from_ymd_opt(2005, 1, 1).unwrap();
    let epoch_sec_start: i64 = date.and_hms_opt(0, 0, 0).unwrap().and_utc().timestamp();

    let dataset: FinATDataset = FinATDataset::new(
        String::from("nano"),
        45,
        120,
        epoch_sec_start,
        None,
        1,
        true,
        false,
    );
    let mut batched_dataset: FinATBatchedDS = FinATBatchedDS::new(dataset, BATCH_SIZE);

    assert!(!batched_dataset.is_empty());

    let expected_batches: usize = batched_dataset.len();
    let mut yielded_batches: usize = 0;

    while batched_dataset.has_next() {
        let batch: WindowBatch = batched_dataset.next_norm_wind_batched();

        assert!(batch.tickers.len() == BATCH_SIZE);
        assert!(batch.xs.size()[0] == BATCH_SIZE as i64);
        assert!(batch.ys.size()[0] == BATCH_SIZE as i64);

        if rand::rng().random_range(0..=100) == 50 {
            log::info!(
                "Produced batch {yielded_batches}/{expected_batches}. Tickers: {:?}",
                batch.tickers
            );
        }

        yielded_batches += 1;
    }

    assert!(yielded_batches == expected_batches);
}

#[test]
fn time_sorted_test() {
    prepare();

    let date: NaiveDate = NaiveDate::from_ymd_opt(2025, 1, 1).unwrap();
    let epoch_sec_start: i64 = date.and_hms_opt(0, 0, 0).unwrap().and_utc().timestamp();

    let dataset: FinATDataset = FinATDataset::new(
        String::from("nano"),
        45,
        120,
        epoch_sec_start,
        None,
        45,
        false,
        true,
    );
    let mut sorted_dataset: FinATDataset = dataset;

    assert!(sorted_dataset.time_sorted);
    assert!(!sorted_dataset.is_empty());

    let mut previous_epoch_s: i64 = 0;
    let mut window_count: usize = 0;

    while sorted_dataset.has_next() {
        let (ticker, close_timestamp, _) = sorted_dataset.next_window();

        assert!(close_timestamp >= previous_epoch_s);
        log::info!("Window {window_count}: ticker={ticker}, epoch_s={close_timestamp}");

        previous_epoch_s = close_timestamp;
        window_count += 1;
    }

    assert!(window_count == sorted_dataset.len());
}
