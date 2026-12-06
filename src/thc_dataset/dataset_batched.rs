// TO DO Review & TEST

use tch::Tensor;

use crate::thc_dataset::dataset::FinATDataset;

pub struct FinATBatchedDS {
    dataset: FinATDataset,
    batch_size: usize,
}

impl FinATBatchedDS {
    pub fn new(dataset: FinATDataset, batch_size: usize) -> FinATBatchedDS {
        assert!(batch_size > 0);
        FinATBatchedDS {
            dataset,
            batch_size,
        }
    }

    pub fn len(&self) -> usize {
        self.dataset.len() / self.batch_size
    }

    pub fn reset(&mut self) {
        self.dataset.reset();
    }

    pub fn has_next(&self) -> bool {
        self.dataset.remaining() >= self.batch_size
    }

    pub fn next_norm_wind_batched(&mut self) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor) {
        assert!(self.has_next());

        let mut xs_list: Vec<Tensor> = Vec::with_capacity(self.batch_size);
        let mut ys_list: Vec<Tensor> = Vec::with_capacity(self.batch_size);
        let mut init_close_list: Vec<Tensor> = Vec::with_capacity(self.batch_size);
        let mut avg_vol_list: Vec<Tensor> = Vec::with_capacity(self.batch_size);
        let mut mean_list: Vec<Tensor> = Vec::with_capacity(self.batch_size);
        let mut std_list: Vec<Tensor> = Vec::with_capacity(self.batch_size);

        for _ in 0..self.batch_size {
            let (x_ts, y_ts, init_close_ts, avg_vol_ts, mean_ts, std_ts) =
                self.dataset.next_norm_window();

            xs_list.push(x_ts);
            ys_list.push(y_ts);
            init_close_list.push(init_close_ts);
            avg_vol_list.push(avg_vol_ts);
            mean_list.push(mean_ts);
            std_list.push(std_ts);
        }

        let xs: Tensor = Tensor::stack(&xs_list, 0);
        let ys: Tensor = Tensor::stack(&ys_list, 0);
        let init_close: Tensor = Tensor::stack(&init_close_list, 0);
        let avg_vol: Tensor = Tensor::stack(&avg_vol_list, 0);
        let mean: Tensor = Tensor::stack(&mean_list, 0);
        let std: Tensor = Tensor::stack(&std_list, 0);

        (xs, ys, init_close, avg_vol, mean, std)
    }
}
