use tch::Kind;
use tch::Tensor;

use crate::common::defaults::EPSILON;
use crate::thc_dataset::dataset_batched::WindowBatch;

const CLOSE_COLUMN: i64 = 1;
const SESSION_AXIS: i64 = 1;
const LAST_AXIS: i64 = -1;

pub struct DecodedWindow {
    pub ticker: String,
    pub close_timestamp: i64,
    pub last_history_close_p: f64,
    // [Tf]
    pub forecast_close_p_path: Tensor,
    pub forecast_tot_return: f64,
}

pub fn decode_forecast(windows: &WindowBatch, prediction: &Tensor) -> Vec<DecodedWindow> {
    decode(windows, prediction)
}

pub fn decode_realized(windows: &WindowBatch) -> Vec<DecodedWindow> {
    decode(windows, &windows.ys)
}

fn decode(windows: &WindowBatch, forecast_batches: &Tensor) -> Vec<DecodedWindow> {
    assert!(forecast_batches.size() == windows.ys.size());
    assert!(forecast_batches.isfinite().all().int64_value(&[]) != 0);

    // [B, 1, F]
    let std: Tensor = &windows.std.unsqueeze(SESSION_AXIS) + EPSILON;
    let mean: Tensor = windows.mean.unsqueeze(SESSION_AXIS);
    assert!(std.min().double_value(&[]) > 0.0);

    // [B, Tf]
    let forecast_close_logret_cumsum: Tensor = 
        // [B, Tf, F]
        (forecast_batches * &std + &mean)
        // [B, Tf]
        .select(LAST_AXIS, CLOSE_COLUMN)
        // [B, Tf]
        .cumsum(SESSION_AXIS, Kind::Float);
    
    // [B, Tl]
    let lookback_close_logret_cumsum: Tensor = 
        // [B, Tl, F]
        (&windows.xs * &std + &mean)
        // [B, Tl]
        .select(LAST_AXIS, CLOSE_COLUMN)
        // [B, Tl]
        .cumsum(SESSION_AXIS, Kind::Float);

    // [B]
    let last_history_close_p: Tensor = 
        // [B]
        windows.window_init_close.flatten(0, LAST_AXIS)
        * 
        // [B]
        lookback_close_logret_cumsum.select(SESSION_AXIS, -1).exp();

    assert!(last_history_close_p.isfinite().all().int64_value(&[]) != 0);
    assert!(last_history_close_p.min().double_value(&[]) > 0.0);

    // [B, Tf]
    let forecast_close_p_paths: Tensor =
        // [B, 1]
        last_history_close_p.unsqueeze(SESSION_AXIS) 
        * 
        // [B, Tf]
        forecast_close_logret_cumsum.exp();

    assert!(forecast_close_p_paths.isfinite().all().int64_value(&[]) != 0);
    assert!(forecast_close_p_paths.min().double_value(&[]) > 0.0);

    // [B]
    let forecast_tot_return: Tensor =
        forecast_close_p_paths.select(SESSION_AXIS, -1) / &last_history_close_p - 1.0;

    let mut decoded_vec: Vec<DecodedWindow> = Vec::with_capacity(windows.tickers.len());
    for idx in 0..windows.tickers.len() {
        decoded_vec.push(DecodedWindow {
            ticker: windows.tickers[idx].clone(),
            close_timestamp: windows.close_timestamps[idx],
            last_history_close_p: last_history_close_p.double_value(&[idx as i64]),
            forecast_close_p_path: forecast_close_p_paths.get(idx as i64),
            forecast_tot_return: forecast_tot_return.double_value(&[idx as i64]),
        });
    }

    decoded_vec
}
