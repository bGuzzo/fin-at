use fin_at::data::core::refresh_datasets;

pub fn main() {
    env_logger::init();
    refresh_datasets().unwrap();
}
