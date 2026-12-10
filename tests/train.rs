#[path = "utils.rs"]
mod utils;

use crate::utils::prepare;
use fin_at::train::config_prov::build_config;

#[test]
fn config_loader_test() {
    prepare();
    build_config("nano");
    build_config("large");
}
