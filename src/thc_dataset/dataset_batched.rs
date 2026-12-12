use tch::Tensor;

use crate::thc_dataset::dataset::{FinATDataset, WindowSample};

pub struct WindowBatch {
    pub tickers: Vec<String>,
    pub close_timestamps: Vec<i64>,
    /// [batch, lookback, features]
    pub xs: Tensor,
    /// [batch, forecast, features]
    pub ys: Tensor,
    /// [batch, 1]
    pub window_init_close: Tensor,
    /// [batch, 1]
    pub avg_vol: Tensor,
    /// [batch, features]
    pub mean: Tensor,
    /// [batch, features]
    pub std: Tensor,
}

pub struct FinATBatchedDS {
    pub dataset: FinATDataset,
    pub batch_size: usize,
}

impl FinATBatchedDS {
    pub fn new(dataset: FinATDataset, batch_size: usize) -> FinATBatchedDS {
        assert!(batch_size > 0);
        FinATBatchedDS {
            dataset,
            batch_size,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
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

    pub fn next_norm_wind_batched(&mut self) -> WindowBatch {
        assert!(self.has_next());

        let mut tickers_list: Vec<String> = Vec::with_capacity(self.batch_size);
        let mut close_timestamps_list: Vec<i64> = Vec::with_capacity(self.batch_size);
        let mut xs_list: Vec<Tensor> = Vec::with_capacity(self.batch_size);
        let mut ys_list: Vec<Tensor> = Vec::with_capacity(self.batch_size);
        let mut window_init_close_list: Vec<Tensor> = Vec::with_capacity(self.batch_size);
        let mut avg_vol_list: Vec<Tensor> = Vec::with_capacity(self.batch_size);
        let mut mean_list: Vec<Tensor> = Vec::with_capacity(self.batch_size);
        let mut std_list: Vec<Tensor> = Vec::with_capacity(self.batch_size);

        for _ in 0..self.batch_size {
            let sample: WindowSample = self.dataset.next_norm_window();

            tickers_list.push(sample.ticker);
            close_timestamps_list.push(sample.close_timestamp);
            xs_list.push(sample.xs);
            ys_list.push(sample.ys);
            window_init_close_list.push(sample.window_init_close);
            avg_vol_list.push(sample.avg_vol);
            mean_list.push(sample.mean);
            std_list.push(sample.std);
        }

        let xs: Tensor = Tensor::stack(&xs_list, 0);
        let ys: Tensor = Tensor::stack(&ys_list, 0);
        let window_init_close: Tensor = Tensor::stack(&window_init_close_list, 0);
        let avg_vol: Tensor = Tensor::stack(&avg_vol_list, 0);
        let mean: Tensor = Tensor::stack(&mean_list, 0);
        let std: Tensor = Tensor::stack(&std_list, 0);

        WindowBatch {
            tickers: tickers_list,
            close_timestamps: close_timestamps_list,
            xs,
            ys,
            window_init_close,
            avg_vol,
            mean,
            std,
        }
    }
}
