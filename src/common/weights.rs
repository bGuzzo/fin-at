pub fn compute_weights(returns_vect: &[f64]) -> Vec<f64> {
    let divisor: f64 = returns_vect
        .iter()
        .filter(|forecast_return| **forecast_return > 0.0)
        .sum();

    returns_vect
        .iter()
        .map(|forecast_return| {
            if *forecast_return <= 0.0 {
                0.0
            } else {
                forecast_return / divisor
            }
        })
        .collect()
}
