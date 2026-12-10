use std::collections::HashMap;
use std::f64::consts::E;

use polars::prelude::*;
use tch::Tensor;

use crate::common::defaults::{
    COL_ADJ_CLOSE, COL_ADJ_HIGH, COL_ADJ_LOW, COL_ADJ_OPEN, COL_EPOCH_SEC, COL_R_CLOSE, COL_R_HIGH,
    COL_R_LOW, COL_R_OPEN, COL_R_VOLUME, COL_VOLUME, EPSILON, RETURN_COLUMNS,
};

pub fn filter_dataset(
    dataset: &HashMap<String, DataFrame>,
    start_epoch_s: i64,
    end_epoch_s: i64,
) -> HashMap<String, DataFrame> {
    let mut filtered_dataset: HashMap<String, DataFrame> = HashMap::new();

    for tk_df_pair in dataset {
        let sorted_df: DataFrame = sort_by_epoch(tk_df_pair.1);
        let epoch_series: &ChunkedArray<Int64Type> =
            sorted_df.column(COL_EPOCH_SEC).unwrap().i64().unwrap();

        let start_offset: usize = epoch_series
            .iter()
            .position(|val| val.unwrap() >= start_epoch_s)
            .unwrap_or(epoch_series.len());

        let end_offset: usize = epoch_series
            .iter()
            .position(|val| val.unwrap() > end_epoch_s)
            .unwrap_or(epoch_series.len());

        assert!(end_offset - start_offset > 0);
        let sliced_df: DataFrame = sorted_df.slice(start_offset as i64, end_offset - start_offset);
        filtered_dataset.insert(tk_df_pair.0.clone(), sliced_df);
    }

    filtered_dataset
}

fn sort_by_epoch(dataframe: &DataFrame) -> DataFrame {
    let epoch_series: &ChunkedArray<Int64Type> =
        dataframe.column(COL_EPOCH_SEC).unwrap().i64().unwrap();

    if is_sorted_epoch(epoch_series) {
        return dataframe.clone();
    }

    log::warn!("Dataframe is not sorted by {COL_EPOCH_SEC}. Sorting it.");

    dataframe
        .sort([COL_EPOCH_SEC], SortMultipleOptions::new())
        .unwrap()
}

fn is_sorted_epoch(epoch_series: &ChunkedArray<Int64Type>) -> bool {
    epoch_series
        .iter()
        .zip(epoch_series.iter().skip(1))
        .all(|pair| pair.0 <= pair.1)
}

pub fn slice_by_epoch(
    dataframe: &DataFrame,
    start_epoch_s: i64,
    end_epoch_s: i64,
) -> PolarsResult<DataFrame> {
    let epoch_series: &ChunkedArray<Int64Type> = dataframe.column(COL_EPOCH_SEC)?.i64()?;

    let start_offset: usize = epoch_series
        .iter()
        .position(|epoch_value| epoch_value.is_some_and(|epoch| epoch >= start_epoch_s))
        .unwrap_or(epoch_series.len());

    let end_offset: usize = epoch_series
        .iter()
        .position(|epoch_value| epoch_value.is_some_and(|epoch| epoch > end_epoch_s))
        .unwrap_or(epoch_series.len());

    Ok(dataframe.slice(start_offset as i64, end_offset.saturating_sub(start_offset)))
}

pub fn normalize_window(df: &DataFrame, avg_vol: f64) -> PolarsResult<DataFrame> {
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

pub fn frame_to_samples(dataframe: &DataFrame, column_names: &[&str]) -> Vec<f32> {
    let series_vec: Vec<&Float64Chunked> = column_names
        .iter()
        .map(|column_name| dataframe.column(column_name).unwrap().f64().unwrap())
        .collect();

    let row_count: usize = dataframe.height();
    let mut values_vec: Vec<f32> = Vec::with_capacity(row_count * column_names.len());
    for row_idx in 0..row_count {
        for series in &series_vec {
            values_vec.push(series.get(row_idx).unwrap() as f32);
        }
    }

    values_vec
}

pub fn compute_avg_std(x_raw: &DataFrame) -> (Vec<f64>, Vec<f64>) {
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

pub fn apply_zscore(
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

pub fn window_tensors(x_norm: &DataFrame, y_norm: &DataFrame) -> (Tensor, Tensor) {
    let x_vec: Vec<f32> = frame_to_samples(x_norm, &RETURN_COLUMNS);
    let y_vec: Vec<f32> = frame_to_samples(y_norm, &RETURN_COLUMNS);
    let feature_count: i64 = RETURN_COLUMNS.len() as i64;

    let x_ts: Tensor = Tensor::from_slice(&x_vec).reshape([x_norm.height() as i64, feature_count]);
    let y_ts: Tensor = Tensor::from_slice(&y_vec).reshape([y_norm.height() as i64, feature_count]);

    (x_ts, y_ts)
}
