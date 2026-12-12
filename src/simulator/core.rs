use std::collections::HashMap;

use chrono::DateTime;

use tch::Device;

use crate::common::decoder::DecodedWindow;
use crate::model::fin_at::FinAT;
use crate::simulator::utils::Position;
use crate::simulator::utils::build_day_positions;
use crate::simulator::utils::decode_session_windows;
use crate::simulator::utils::group_windows_by_day;
use crate::simulator::utils::sum_final_usd;
use crate::thc_dataset::dataset_batched::FinATBatchedDS;
use crate::thc_dataset::dataset_batched::WindowBatch;

const START_USD: f64 = 100.0;

pub fn simulate_allocations(test_set: &mut FinATBatchedDS, model: &FinAT, device: Device) -> f64 {
    let th_best_ret: f64 = simulate(Some((model, device)), test_set);
    log::debug!("Simulated portfolio return: {th_best_ret}%");
    return th_best_ret;
}

pub fn simulate_oracle(test_set: &mut FinATBatchedDS) -> f64 {
    let th_best_ret: f64 = simulate(None, test_set);
    log::debug!("Theoretical best portfolio return: {th_best_ret}%");
    return th_best_ret;
}

fn simulate(model: Option<(&FinAT, Device)>, test_set: &mut FinATBatchedDS) -> f64 {
    let mut simulation_type: &str = "[Model]";
    if model.is_none() {
        log::debug!("[Th] Computing theoretical best portfolio");
        simulation_type = "[Th]";
    } else {
        log::debug!("[Model] Computing portfolio allocations.");
    }

    test_set.reset();
    assert!(!test_set.dataset.shuffle);
    assert!(test_set.dataset.time_sorted);

    let mut positions_vect: Vec<(i64, Vec<Position>)> = Vec::new();
    let sessions_vect: Vec<(i64, Vec<WindowBatch>)> = group_windows_by_day(test_set);
    let mut last_px: HashMap<String, f64> = HashMap::new();
    let mut cash: f64 = 0.0;
    let mut contribution: f64 = 0.0;

    for session_tuple in sessions_vect {
        cash += START_USD;
        contribution += START_USD;

        let day_string: String = DateTime::from_timestamp(session_tuple.0, 0)
            .unwrap()
            .format("%Y-%m-%d")
            .to_string();
        let log_prefix: &String = &format!("[{}] - {}", day_string, simulation_type);

        let decoded_windows: Vec<DecodedWindow> =
            decode_session_windows(session_tuple.1, model, &mut last_px);
        let day_pos: Vec<Position> = build_day_positions(decoded_windows, cash, log_prefix);
        let at_least_one_buy: bool = !day_pos.is_empty();

        positions_vect.push((session_tuple.0, day_pos));

        if at_least_one_buy {
            cash = 0.0;
        } else {
            log::debug!("{log_prefix} found no positive return, keeping cash");
        }
    }

    log::debug!(
        "{simulation_type} All positions bought. Cash={cash}$, Contributions={contribution}$"
    );

    let final_usd: f64 = sum_final_usd(positions_vect, &last_px, cash);
    assert!(final_usd.is_finite());
    assert!(contribution > 0.0);

    let portfolio_return: f64 = (final_usd / contribution - 1.0) * 100.0;
    log::debug!(
        "{simulation_type} Simulation terminated. Initial value: {contribution}$. Final value: {final_usd}$. Return: {portfolio_return}%"
    );
    portfolio_return
}
