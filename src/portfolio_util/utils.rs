use std::collections::HashMap;
use std::path::Path;
use std::path::PathBuf;

use chrono::DateTime;
use polars::prelude::*;
use tch::Device;
use tch::Kind;
use tch::Tensor;
use tch::nn;
use tch::nn::ModuleT;

use crate::common::decoder::DecodedWindow;
use crate::common::decoder::decode_forecast;
use crate::common::defaults::COL_EPOCH_SEC;
use crate::common::defaults::FORECAST_LEN;
use crate::common::defaults::LOOKBACK_LEN;
use crate::common::encoder::EncodedWindow;
use crate::common::encoder::encode_window;
use crate::model::fin_at::FinAT;
use crate::thc_dataset::dataset_batched::WindowBatch;
use crate::train::config_prov::TrainConfig;
use crate::train::iteration::utils::build_model;

use crate::portfolio_util::core::PortfolioOutput;
use crate::portfolio_util::core::TickerWeight;

#[derive(Debug, Clone)]
pub struct Prediction {
    pub ticker: String,
    pub close_timestamp: i64,
    pub forecast_return: f64,
}

pub fn resolve_checkpoint_dir(path_arg: Option<String>) -> PathBuf {
    let checkpoint_dir: PathBuf = path_arg
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new("checkpoint").join("latest"));

    log::info!("Resolved checkpoint folder: {}.", checkpoint_dir.display());
    checkpoint_dir
}

pub fn load_model(checkpoint_dir: &Path, config: &TrainConfig) -> FinAT {
    let vs: nn::VarStore = nn::VarStore::new(Device::Cpu);
    let model: FinAT = build_model(&vs, config);
    let model_path: PathBuf = checkpoint_dir.join("model.pt");

    vs.read_safetensors(&model_path).unwrap();

    log::info!(
        "Loaded model from {} with {} variables.",
        model_path.display(),
        vs.variables().len()
    );

    model
}

pub fn predict_tickers(
    model: &FinAT,
    dataset_map: &HashMap<String, DataFrame>,
    tickers_vect: &[String],
) -> Vec<Prediction> {
    tickers_vect
        .iter()
        .map(|ticker| predict_ticker(model, dataset_map.get(ticker).unwrap(), ticker))
        .collect()
}

pub fn build_output(
    checkpoint_dir: &Path,
    prediction_vect: Vec<Prediction>,
    weights_vect: &[f64],
) -> PortfolioOutput {
    let close_timestamp: i64 = prediction_vect
        .iter()
        .map(|prediction| prediction.close_timestamp)
        .max()
        .unwrap();
    let close_date: String = format_date(close_timestamp);

    PortfolioOutput {
        checkpoint: checkpoint_dir.display().to_string(),
        timestamp: close_date,
        weights: prediction_vect
            .into_iter()
            .zip(weights_vect)
            .filter(|(_prediction, weight)| **weight > 0.0)
            .map(|(prediction, weight)| TickerWeight {
                ticker: prediction.ticker,
                weight: *weight,
                forecast_return: prediction.forecast_return,
            })
            .collect(),
    }
}

pub fn format_weights(prediction_vect: &[Prediction], weights_vect: &[f64]) -> String {
    let pairs_vect: Vec<String> = prediction_vect
        .iter()
        .zip(weights_vect)
        .filter(|(_prediction, weight)| **weight > 0.0)
        .map(|(prediction, weight)| format!("{}={weight:.4}", prediction.ticker))
        .collect();

    if pairs_vect.is_empty() {
        return String::from("all cash");
    }

    pairs_vect.join(", ")
}

pub fn format_date(epoch_sec: i64) -> String {
    DateTime::from_timestamp(epoch_sec, 0)
        .unwrap()
        .format("%Y-%m-%d")
        .to_string()
}

fn predict_ticker(model: &FinAT, ticker_df: &DataFrame, ticker: &str) -> Prediction {
    let window_size: usize = LOOKBACK_LEN + 1;
    let row_count: usize = ticker_df.height();
    assert!(
        row_count >= window_size,
        "Ticker {ticker} has {row_count} rows, minimum is {window_size}."
    );

    let start_idx: usize = row_count - window_size;
    let window_df: DataFrame = ticker_df.slice(start_idx as i64, window_size);
    let epoch_series: &ChunkedArray<Int64Type> =
        window_df.column(COL_EPOCH_SEC).unwrap().i64().unwrap();
    let close_timestamp: i64 = epoch_series.get(LOOKBACK_LEN).unwrap();
    let encoded: EncodedWindow = encode_window(&window_df, LOOKBACK_LEN, None);
    let batch: WindowBatch = build_batch(encoded, ticker, close_timestamp);
    let prediction: Tensor = model.forward_t(&batch.xs, false);
    let decoded: DecodedWindow = decode_forecast(&batch, &prediction).pop().unwrap();

    log::debug!(
        "Predicted {ticker} return={:.8}; close_date={}.",
        decoded.forecast_tot_return,
        format_date(close_timestamp)
    );

    if decoded.forecast_tot_return <= 0.0 {
        log::warn!(
            "Skipped {ticker}: forecast return={:.8} is not positive.",
            decoded.forecast_tot_return
        );
    }

    Prediction {
        ticker: String::from(ticker),
        close_timestamp,
        forecast_return: decoded.forecast_tot_return,
    }
}

fn build_batch(encoded: EncodedWindow, ticker: &str, close_timestamp: i64) -> WindowBatch {
    let feature_count: i64 = encoded.xs.size()[1];
    let xs: Tensor = encoded.xs.unsqueeze(0);
    let ys: Tensor = Tensor::zeros(
        [1, FORECAST_LEN as i64, feature_count],
        (Kind::Float, Device::Cpu),
    );

    WindowBatch {
        tickers: vec![String::from(ticker)],
        close_timestamps: vec![close_timestamp],
        xs,
        ys,
        window_init_close: encoded.window_init_close.unsqueeze(0),
        avg_vol: encoded.avg_vol.unsqueeze(0),
        mean: encoded.mean.unsqueeze(0),
        std: encoded.std.unsqueeze(0),
    }
}
