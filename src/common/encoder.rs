use std::f64::consts::E;

use polars::prelude::*;
use tch::Tensor;

use crate::common::defaults::{
    COL_ADJ_CLOSE, COL_ADJ_HIGH, COL_ADJ_LOW, COL_ADJ_OPEN, COL_R_CLOSE, COL_R_HIGH, COL_R_LOW,
    COL_R_OPEN, COL_R_VOLUME, COL_VOLUME, EPSILON, RETURN_COLUMNS,
};

pub struct EncodedWindow {
    pub xs: Tensor,
    pub ys: Option<Tensor>,
    pub window_init_close: Tensor,
    pub avg_vol: Tensor,
    pub mean: Tensor,
    pub std: Tensor,
}

pub fn encode_window(
    df: &DataFrame,
    lookback_len: usize,
    forecast_len: Option<usize>,
) -> EncodedWindow {
    let expected_rows: usize = lookback_len + 1 + forecast_len.unwrap_or(0);
    assert!(df.height() == expected_rows);

    let avg_vol: f64 = df
        .slice(1, lookback_len)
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

    let returns_df: DataFrame = normalize_window(df, avg_vol).unwrap();
    let returns_tail: DataFrame = returns_df.slice(1, returns_df.height() - 1);
    assert_finite_returns(&returns_tail);
    let x_raw: DataFrame = returns_df.slice(1, lookback_len);
    let (mean_params, std_params): (Vec<f64>, Vec<f64>) = compute_avg_std(&x_raw);

    let zscore_df: DataFrame = apply_zscore(&returns_df, &mean_params, &std_params).unwrap();
    let x_norm: DataFrame = zscore_df.slice(1, lookback_len);
    let x_ts: Tensor = frame_tensor(&x_norm);
    let ys: Option<Tensor> = forecast_len.map(|forecast_len| {
        let y_norm: DataFrame = zscore_df.slice((lookback_len + 1) as i64, forecast_len);
        frame_tensor(&y_norm)
    });
    let mean_vec: Vec<f32> = mean_params.iter().map(|val| *val as f32).collect();
    let std_vec: Vec<f32> = std_params.iter().map(|val| *val as f32).collect();

    log::debug!(
        "Encoded window with lookback={lookback_len}, forecast={forecast_len:?}, rows={}.",
        df.height()
    );

    EncodedWindow {
        xs: x_ts,
        ys,
        window_init_close: Tensor::from_slice(&[window_init_close as f32]),
        avg_vol: Tensor::from_slice(&[avg_vol as f32]),
        mean: Tensor::from_slice(&mean_vec),
        std: Tensor::from_slice(&std_vec),
    }
}

fn assert_finite_returns(returns_df: &DataFrame) {
    for column_name in RETURN_COLUMNS {
        let series: &Float64Chunked = returns_df.column(column_name).unwrap().f64().unwrap();

        assert!(
            series
                .iter()
                .all(|value| value.is_some_and(|val| val.is_finite()))
        );
    }
}

fn normalize_window(df: &DataFrame, avg_vol: f64) -> PolarsResult<DataFrame> {
    let prev_close: Expr = col(COL_ADJ_CLOSE).shift(lit(1_i32));

    df.clone()
        .lazy()
        .select([
            (col(COL_ADJ_OPEN) / prev_close.clone())
                .log(lit(E))
                .alias(COL_R_OPEN),
            (col(COL_ADJ_CLOSE) / prev_close.clone())
                .log(lit(E))
                .alias(COL_R_CLOSE),
            (col(COL_ADJ_HIGH) / prev_close.clone())
                .log(lit(E))
                .alias(COL_R_HIGH),
            (col(COL_ADJ_LOW) / prev_close).log(lit(E)).alias(COL_R_LOW),
            ((col(COL_VOLUME) + lit(EPSILON)) / lit(avg_vol + EPSILON))
                .log(lit(E))
                .alias(COL_R_VOLUME),
        ])
        .collect()
}

fn compute_avg_std(x_raw: &DataFrame) -> (Vec<f64>, Vec<f64>) {
    let mut mean_params: Vec<f64> = Vec::with_capacity(RETURN_COLUMNS.len());
    let mut std_params: Vec<f64> = Vec::with_capacity(RETURN_COLUMNS.len());

    for column_name in RETURN_COLUMNS {
        let series: &Float64Chunked = x_raw.column(column_name).unwrap().f64().unwrap();
        assert!(series.null_count() == 0);
        mean_params.push(series.mean().unwrap_or(0.0));
        std_params.push(series.std(0).unwrap_or(0.0));
    }

    (mean_params, std_params)
}

fn apply_zscore(
    returns_df: &DataFrame,
    mean_params: &[f64],
    std_params: &[f64],
) -> PolarsResult<DataFrame> {
    let zscore_exprs_vec: Vec<Expr> = RETURN_COLUMNS
        .iter()
        .zip(mean_params)
        .zip(std_params)
        .map(|((column_name, mean_value), std_value)| {
            ((col(*column_name) - lit(*mean_value)) / lit(std_value + EPSILON)).alias(*column_name)
        })
        .collect();

    returns_df.clone().lazy().select(zscore_exprs_vec).collect()
}

fn frame_tensor(dataframe: &DataFrame) -> Tensor {
    let series_vec: Vec<&Float64Chunked> = RETURN_COLUMNS
        .iter()
        .map(|column_name| dataframe.column(column_name).unwrap().f64().unwrap())
        .collect();

    let row_count: usize = dataframe.height();
    let mut values_vec: Vec<f32> = Vec::with_capacity(row_count * RETURN_COLUMNS.len());
    for row_idx in 0..row_count {
        for series in &series_vec {
            values_vec.push(series.get(row_idx).unwrap() as f32);
        }
    }

    Tensor::from_slice(&values_vec).reshape([row_count as i64, RETURN_COLUMNS.len() as i64])
}
