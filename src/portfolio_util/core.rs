use std::collections::HashMap;
use std::path::PathBuf;

use polars::frame::DataFrame;
use serde::Serialize;

use crate::common::output::OutputYaml;
use crate::common::output::load_output;
use crate::common::weights::compute_weights;
use crate::data::core::get_dataset;
use crate::model::fin_at::FinAT;
use crate::portfolio_util::utils::Prediction;
use crate::portfolio_util::utils::build_output;
use crate::portfolio_util::utils::format_date;
use crate::portfolio_util::utils::format_weights;
use crate::portfolio_util::utils::load_model;
use crate::portfolio_util::utils::predict_tickers;
use crate::portfolio_util::utils::resolve_checkpoint_dir;
use crate::train::config_prov::TrainConfig;

#[derive(Debug, Serialize)]
pub struct PortfolioOutput {
    pub checkpoint: String,
    pub timestamp: String,
    pub weights: Vec<TickerWeight>,
}

#[derive(Debug, Serialize)]
pub struct TickerWeight {
    pub ticker: String,
    pub weight: f64,
    pub forecast_return: f64,
}

pub fn build_portfolio_output(
    checkpoint_arg: Option<String>,
    tickers_vect: Vec<String>,
) -> PortfolioOutput {
    let checkpoint_dir: PathBuf = resolve_checkpoint_dir(checkpoint_arg);
    let output: OutputYaml = load_output(&checkpoint_dir);
    let config: &TrainConfig = &output.model;
    let model: FinAT = load_model(&checkpoint_dir, config);
    let dataset_map: HashMap<String, DataFrame> = get_dataset(&config.data.dataset_id).unwrap();

    for ticker in &tickers_vect {
        assert!(
            dataset_map.contains_key(ticker),
            "Ticker {ticker} not found in dataset {}.",
            config.data.dataset_id
        );
    }

    log::info!(
        "Loaded dataset {} with requested tickers: {tickers_vect:?}.",
        config.data.dataset_id
    );

    let prediction_vect: Vec<Prediction> = predict_tickers(&model, &dataset_map, &tickers_vect);
    let returns_vect: Vec<f64> = prediction_vect
        .iter()
        .map(|prediction| prediction.forecast_return)
        .collect();
    let weights_vect: Vec<f64> = compute_weights(&returns_vect);
    let close_timestamp: i64 = prediction_vect
        .iter()
        .map(|prediction| prediction.close_timestamp)
        .max()
        .unwrap();

    log::info!(
        "Computed portfolio weights for close date {}: {}.",
        format_date(close_timestamp),
        format_weights(&prediction_vect, &weights_vect)
    );

    build_output(&checkpoint_dir, prediction_vect, &weights_vect)
}
