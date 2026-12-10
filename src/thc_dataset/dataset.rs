use std::collections::HashMap;

use chacha20::ChaCha12Rng;
use chrono::Utc;
use polars::frame::DataFrame;
use polars::prelude::*;
use rand::seq::SliceRandom;
use rand_core::SeedableRng;
use tch::Tensor;

use crate::common::defaults::{COL_ADJ_CLOSE, COL_EPOCH_SEC, COL_VOLUME, SEED};
use crate::data::data::get_dataset;
use crate::thc_dataset::utils::{
    apply_zscore, assert_finite_returns, compute_avg_std, filter_dataset, normalize_window,
    window_tensors,
};

#[derive(Clone, Debug)]
struct TickerWindow {
    ticker: String,
    start_idx: usize,
    anchor_epoch_s: i64,
}

pub struct WindowSample {
    pub ticker: String,
    pub window_epoch_s: i64,
    pub xs: Tensor,
    pub ys: Tensor,
    pub window_init_close: Tensor,
    pub avg_vol: Tensor,
    pub mean: Tensor,
    pub std: Tensor,
}

#[derive(Debug)]
pub struct FinATDataset {
    pub dataset_id: String,
    pub forecast_len: usize,
    pub lookback_len: usize,
    pub start_epoch_s: i64,
    pub end_epoch_s: i64,
    pub stride: usize,
    pub shuffle: bool,
    pub time_sorted: bool,
    window_size: usize,
    filtered_dataset: HashMap<String, DataFrame>,
    windows_vect: Vec<TickerWindow>,
    curr_idx: usize,
    rng: ChaCha12Rng,
}

impl FinATDataset {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        dataset_id: String,
        forecast_len: usize,
        lookback_len: usize,
        start_epoch_s: i64,
        end_epoch_s: Option<i64>,
        stride: usize,
        shuffle: bool,
        time_sorted: bool,
    ) -> FinATDataset {
        let end_epoch_s: i64 = end_epoch_s.unwrap_or(Utc::now().timestamp());
        assert!(forecast_len > 0);
        assert!(lookback_len > 0);
        assert!(start_epoch_s > 0);
        assert!(stride > 0);
        assert!(end_epoch_s > start_epoch_s);
        assert!(!(shuffle && time_sorted));

        let filtered_dataset: HashMap<String, DataFrame> = filter_dataset(
            get_dataset(&dataset_id).unwrap(),
            start_epoch_s,
            end_epoch_s,
        );

        let mut windows_vect: Vec<TickerWindow> = Vec::new();
        // +1 for the additional closure day needed.
        let window_size: usize = forecast_len + lookback_len + 1;
        // Ensure determinism for unshuffled datasets
        let mut td_pairs_vec: Vec<(&String, &DataFrame)> = filtered_dataset.iter().collect();
        td_pairs_vec.sort_by(|a, b| a.0.cmp(b.0));

        for td_pair in td_pairs_vec {
            let df: &DataFrame = td_pair.1;
            let ticker_str: &String = td_pair.0;
            let df_len: usize = df.height();

            if df_len < window_size {
                log::warn!(
                    "Ticker {ticker_str} of dataset {dataset_id} has not enough data points. 
                    Minimum: {window_size}, found: {df_len}. Skipped"
                );
                continue;
            }

            let epoch_series: &ChunkedArray<Int64Type> =
                df.column(COL_EPOCH_SEC).unwrap().i64().unwrap();
            let max_windows: usize = ((df_len - window_size) / stride) + 1;

            for idx in 0..max_windows {
                let start_idx: usize = stride * idx;
                let anchor_epoch_s: i64 = epoch_series.get(start_idx + lookback_len).unwrap();
                windows_vect.push(TickerWindow {
                    ticker: String::from(ticker_str),
                    start_idx,
                    anchor_epoch_s,
                });
            }
            log::info!("Loaded {max_windows} windows for ticker {ticker_str}");
        }
        log::info!(
            "Loaded {} windows for datadet {dataset_id}",
            windows_vect.len()
        );

        if time_sorted {
            windows_vect.sort_by(|a, b| {
                a.anchor_epoch_s
                    .cmp(&b.anchor_epoch_s)
                    .then_with(|| a.ticker.cmp(&b.ticker))
            });
        }

        let mut rng: ChaCha12Rng = ChaCha12Rng::seed_from_u64(SEED);

        if shuffle {
            windows_vect.shuffle(&mut rng);
        }

        FinATDataset {
            dataset_id,
            forecast_len,
            lookback_len,
            start_epoch_s,
            end_epoch_s,
            stride,
            shuffle,
            time_sorted,
            window_size,
            filtered_dataset,
            windows_vect,
            curr_idx: 0,
            rng,
        }
    }
}

impl FinATDataset {
    pub fn is_empty(&self) -> bool {
        self.windows_vect.is_empty()
    }

    pub fn len(&self) -> usize {
        self.windows_vect.len()
    }

    pub fn reset(&mut self) {
        self.curr_idx = 0;

        if self.shuffle {
            self.rng = ChaCha12Rng::seed_from_u64(SEED);
            self.windows_vect.shuffle(&mut self.rng);
        }
    }

    pub fn has_next(&self) -> bool {
        self.curr_idx < self.len()
    }

    pub fn remaining(&self) -> usize {
        self.len() - self.curr_idx
    }

    pub fn next_window(&mut self) -> (String, i64, DataFrame) {
        assert!(self.has_next());
        let curr_wndwd: &TickerWindow = self.windows_vect.get(self.curr_idx).unwrap();
        let ticker_df: &DataFrame = self.filtered_dataset.get(&curr_wndwd.ticker).unwrap();
        let window_df: DataFrame = ticker_df.slice(curr_wndwd.start_idx as i64, self.window_size);
        let ticker: String = String::from(&curr_wndwd.ticker);
        let window_epoch_s: i64 = curr_wndwd.anchor_epoch_s;
        self.curr_idx += 1;

        (ticker, window_epoch_s, window_df)
    }

    pub fn next_norm_window(&mut self) -> WindowSample {
        let (ticker, window_epoch_s, df): (String, i64, DataFrame) = self.next_window();
        assert!(df.height() == self.window_size);

        let avg_vol: f64 = df
            .slice(1, self.lookback_len)
            .column(COL_VOLUME)
            .unwrap()
            .f64()
            .unwrap()
            .mean()
            .unwrap();
        let window_init_close: f64 = df
            .column(COL_ADJ_CLOSE)
            .unwrap()
            .f64()
            .unwrap()
            .get(0)
            .unwrap();

        let returns_df: DataFrame = normalize_window(&df, avg_vol).unwrap();
        let returns_tail: DataFrame = returns_df.slice(1, returns_df.height() - 1);
        assert_finite_returns(&returns_tail);
        let x_raw: DataFrame = returns_df.slice(1, self.lookback_len);
        let (mean_params, std_params): (Vec<f64>, Vec<f64>) = compute_avg_std(&x_raw);

        let zscore_df: DataFrame = apply_zscore(&returns_df, &mean_params, &std_params).unwrap();
        let x_norm: DataFrame = zscore_df.slice(1, self.lookback_len);
        let y_norm: DataFrame = zscore_df.slice((self.lookback_len + 1) as i64, self.forecast_len);

        let (x_ts, y_ts): (Tensor, Tensor) = window_tensors(&x_norm, &y_norm);
        let (init_close_ts, avg_vol_ts): (Tensor, Tensor) = (
            Tensor::from_slice(&[window_init_close as f32]),
            Tensor::from_slice(&[avg_vol as f32]),
        );
        let mean_vec: Vec<f32> = mean_params.iter().map(|val| *val as f32).collect();
        let std_vec: Vec<f32> = std_params.iter().map(|val| *val as f32).collect();
        let (mean_ts, std_ts): (Tensor, Tensor) =
            (Tensor::from_slice(&mean_vec), Tensor::from_slice(&std_vec));

        WindowSample {
            ticker,
            window_epoch_s,
            xs: x_ts,
            ys: y_ts,
            window_init_close: init_close_ts,
            avg_vol: avg_vol_ts,
            mean: mean_ts,
            std: std_ts,
        }
    }
}
