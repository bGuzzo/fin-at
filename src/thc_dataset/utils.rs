use std::collections::HashMap;

use polars::prelude::*;

use crate::common::defaults::COL_EPOCH_SEC;

pub fn filter_dataset(
    dataset: HashMap<String, DataFrame>,
    start_epoch_s: i64,
    end_epoch_s: i64,
) -> HashMap<String, DataFrame> {
    let mut filtered_dataset: HashMap<String, DataFrame> = HashMap::new();

    for (ticker, dataframe) in dataset {
        let sorted_df: DataFrame = sort_by_epoch(dataframe);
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

        assert!(end_offset > start_offset);
        let sliced_df: DataFrame = sorted_df.slice(start_offset as i64, end_offset - start_offset);
        filtered_dataset.insert(ticker, sliced_df);
    }

    filtered_dataset
}

fn sort_by_epoch(dataframe: DataFrame) -> DataFrame {
    let sorted_df: DataFrame = if is_strictly_increasing(&dataframe) {
        dataframe
    } else {
        log::warn!("Dataframe is not strictly increasing by {COL_EPOCH_SEC}. Sorting it.");

        dataframe
            .sort([COL_EPOCH_SEC], SortMultipleOptions::new())
            .unwrap()
    };

    assert!(is_strictly_increasing(&sorted_df));

    sorted_df
}

fn is_strictly_increasing(dataframe: &DataFrame) -> bool {
    let epoch_series: &ChunkedArray<Int64Type> =
        dataframe.column(COL_EPOCH_SEC).unwrap().i64().unwrap();

    epoch_series
        .iter()
        .zip(epoch_series.iter().skip(1))
        .all(|pair| pair.0 < pair.1)
}
