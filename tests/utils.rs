pub fn prepare() {
    match env_logger::try_init() {
        Ok(()) => (),
        Err(_) => (),
    };
}
