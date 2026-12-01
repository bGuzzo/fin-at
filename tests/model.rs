use fin_at::model::block::FinATBlock;
use tch::{
    Device, Kind, Tensor,
    nn::{ModuleT, Path, VarStore},
};

const TCH_DEVICE: Device = Device::Cpu;

#[test]
fn block_test() {
    env_logger::init();
    let var_store: VarStore = VarStore::new(TCH_DEVICE);
    let path: Path<'_> = var_store.root();
    let block: FinATBlock = FinATBlock::new(&path, 8, 2, 2, 0.0);

    let rand_tensor: Tensor = Tensor::rand([1, 4, 8], (Kind::Float, TCH_DEVICE));
    log::info!("Random input tensor: {rand_tensor}");

    let out_tens: Tensor = block.forward_t(&rand_tensor, false);
    log::info!("Block processed tensor: {out_tens}");

    assert_eq!(
        out_tens.size(),
        rand_tensor.size(),
        "Block must preserve the token shape."
    );
    assert!(
        out_tens.allclose(&rand_tensor, 0.0, 0.0, false),
        "Block must be the identity at initialization"
    );
    log::info!("Tensor shape {:?} preserved an block identity confirmed.", out_tens);
}
