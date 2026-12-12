use std::collections::HashMap;
use std::collections::HashSet;

use tch::Device;
use tch::Tensor;
use tch::nn::ModuleT;

use crate::{
    common::decoder::{DecodedWindow, decode_forecast, decode_realized},
    common::defaults::SECONDS_PER_DAY,
    common::weights::compute_weights,
    model::fin_at::FinAT,
    thc_dataset::dataset_batched::{FinATBatchedDS, WindowBatch},
};

pub struct Position {
    pub ticker: String,
    pub close_timestamp: i64,
    pub buy_p: f64,
    pub buy_usd: f64,
    pub curr_usd: f64,
}

pub fn group_windows_by_day(test_set: &mut FinATBatchedDS) -> Vec<(i64, Vec<WindowBatch>)> {
    test_set.reset();
    assert!(test_set.batch_size == 1);
    assert!(!test_set.dataset.shuffle);
    assert!(test_set.dataset.time_sorted);

    let mut windows_group: HashMap<i64, Vec<WindowBatch>> = HashMap::new();
    while test_set.has_next() {
        let batch: WindowBatch = test_set.next_norm_wind_batched();
        let day_tmstp_key: i64 =
            batch.close_timestamps[0].div_euclid(SECONDS_PER_DAY) * SECONDS_PER_DAY;

        assert!(day_tmstp_key > 0);

        windows_group.entry(day_tmstp_key).or_default().push(batch);
    }

    validate_session(&windows_group);

    let mut pairs_vec: Vec<(i64, Vec<WindowBatch>)> = windows_group.into_iter().collect();
    pairs_vec.sort_by_key(|(batch_tmstp, _sessions_vect)| *batch_tmstp);

    assert!(!pairs_vec.is_empty());
    log::debug!(
        "Found {} trading sessions in the test set.",
        pairs_vec.len()
    );
    pairs_vec
}

fn validate_session(windows_group: &HashMap<i64, Vec<WindowBatch>>) {
    assert!(!windows_group.is_empty());

    let day_size: usize = windows_group.values().next().unwrap().len();
    let mut first_tickers: Vec<&String> = Vec::new();
    for (_day_tmstp, day_vect) in windows_group {
        assert!(day_vect.len() == day_size);

        let mut ticker_set: HashSet<&String> = HashSet::new();
        for batch in day_vect {
            assert!(ticker_set.insert(&batch.tickers[0]));
        }

        let mut day_tickers: Vec<&String> = ticker_set.into_iter().collect();
        day_tickers.sort();
        if first_tickers.is_empty() {
            first_tickers = day_tickers;
        } else {
            assert!(day_tickers == first_tickers);
        }
    }
}

pub fn decode_session_windows(
    day_batches: Vec<WindowBatch>,
    model: Option<(&FinAT, Device)>,
    last_px: &mut HashMap<String, f64>,
) -> Vec<DecodedWindow> {
    let mut decoded_windows: Vec<DecodedWindow> = Vec::new();

    for window_batch in day_batches {
        let decoded_window: DecodedWindow = match model {
            Some((fin_at, device)) => {
                let prediction: Tensor = fin_at.forward_t(&window_batch.xs.to(device), false);
                decode_forecast(&window_batch, &prediction.to(Device::Cpu))
                    .pop()
                    .unwrap()
            }
            None => decode_realized(&window_batch).pop().unwrap(),
        };
        let ticker_str: String = decoded_window.ticker.clone();
        let close_p: f64 = decoded_window.last_history_close_p;
        last_px.insert(ticker_str, close_p);
        decoded_windows.push(decoded_window);
    }

    decoded_windows
}

pub fn build_day_positions(
    decoded_windows: Vec<DecodedWindow>,
    cash: f64,
    log_prefix: &str,
) -> Vec<Position> {
    let returns_vect: Vec<f64> = decoded_windows
        .iter()
        .map(|decoded_win| decoded_win.forecast_tot_return)
        .collect();
    let weights_vect: Vec<f64> = compute_weights(&returns_vect);
    let mut day_pos: Vec<Position> = Vec::new();

    for (decoded_win, weight) in decoded_windows.into_iter().zip(weights_vect) {
        if weight <= 0.0 {
            log::debug!(
                "{log_prefix} Found ticker {} with negative return, skipping it",
                decoded_win.ticker
            );
            continue;
        }
        let buy_usd: f64 = weight * cash;
        log::debug!("{log_prefix} Buying {}$ of {}", buy_usd, decoded_win.ticker);

        day_pos.push(Position {
            ticker: decoded_win.ticker,
            close_timestamp: decoded_win.close_timestamp,
            buy_p: decoded_win.last_history_close_p,
            buy_usd: buy_usd,
            curr_usd: buy_usd,
        });
    }

    day_pos
}

pub fn sum_final_usd(
    positions_vect: Vec<(i64, Vec<Position>)>,
    last_px: &HashMap<String, f64>,
    cash: f64,
) -> f64 {
    let mut final_usd: f64 = cash;
    for day_pos in positions_vect {
        for mut position_obj in day_pos.1 {
            let last_p: f64 = *last_px.get(&position_obj.ticker).unwrap();
            position_obj.curr_usd = position_obj.buy_usd * (last_p / position_obj.buy_p);
            assert!(position_obj.curr_usd.is_finite());
            final_usd += position_obj.curr_usd;
        }
    }

    final_usd
}
