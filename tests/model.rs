#[path = "utils.rs"]
mod utils;

use crate::utils::prepare;
use fin_at::model::{block::FinATBlock, fin_at::FinAT};
use tch::{
    Device, Kind, Tensor,
    nn::{ModuleT, Path, VarStore},
};

const TCH_DEVICE: Device = Device::Cpu;

fn prepare_path() -> &'static Path<'static> {
    prepare();

    let var_store: &'static VarStore = Box::leak(Box::new(VarStore::new(TCH_DEVICE)));
    let path: Path<'static> = var_store.root();
    Box::leak(Box::new(path))
}

#[test]
fn block_test() {
    let path: &'static Path<'static> = prepare_path();
    let block: FinATBlock = FinATBlock::new(path, 8, 2, 2, 0.0);

    let rand_tensor: Tensor = Tensor::rand([1, 4, 8], (Kind::Float, TCH_DEVICE));
    log::info!("[BLOCK] Random input tensor: {rand_tensor}");

    let out_tens: Tensor = block.forward_t(&rand_tensor, false);
    log::info!("[BLOCK] Processed tensor: {out_tens}");

    assert_eq!(
        out_tens.size(),
        rand_tensor.size(),
        "Block must preserve the token shape."
    );
    assert!(
        out_tens.allclose(&rand_tensor, 0.0, 0.0, false),
        "Block must be the identity at initialization"
    );
    log::info!(
        "Tensor shape {:?} preserved an block identity confirmed.",
        out_tens
    );
}

#[test]
fn fin_at_test() {
    let path: &'static Path<'static> = prepare_path();

    let seq_len: i64 = 64;
    let fin_at: FinAT = FinAT::new(path, Some(5), Some(5), 8, 2, 4, 0.0, 3, Some(seq_len));

    let rand_tensor: Tensor = Tensor::rand([1, 4, 5], (Kind::Float, TCH_DEVICE));
    log::info!("[Fin-AT] Random input tensor: {rand_tensor}");

    let out_tens: Tensor = fin_at.forward_t(&rand_tensor, false);
    log::info!("[Fin-AT] processed tensor: {out_tens}");

    assert_eq!(
        out_tens.size()[1],
        seq_len,
        "Output tesor seq lenght shoud be {seq_len}"
    )
}
