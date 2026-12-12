use std::env;

use fin_at::portfolio_util::core::build_portfolio_output;

fn main() {
    env_logger::init();

    let tickers_str: String = env::args().nth(1).unwrap();
    let checkpoint_arg: Option<String> = env::args().nth(2);
    let tickers_vect: Vec<String> = tickers_str.split(',').map(String::from).collect();

    log::info!("Requested portfolio weights for tickers: {tickers_vect:?}.");

    let output = build_portfolio_output(checkpoint_arg, tickers_vect);

    println!("{}", serde_saphyr::to_string(&output).unwrap());
}
