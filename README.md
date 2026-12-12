# Fin-AT

> Financial Autoregressive Transformer

---

## Overview

A Rust project to download financial data, train a transformer, and compute
portfolio weights. Entrypoints are separate binaries.

This repo is a work in progress.

---

## Repo Structure

```
src/
  common/        Shared code: encoder, decoder, defaults, output schema, weights
  data/          Data download and dataset loading
  model/         FinAT transformer
  simulator/     Portfolio simulation and oracle return
  thc_dataset/   Dataset windows and batches
  train/         Training loop, config, checkpoint bundle, chart
  portfolio_util/ Inference: predict returns and print portfolio weights
tests/           Integration tests
```

---

## How To Use It

Refresh the data:

```bash
cargo run --bin refresh-data
```

Train a model. Pass the config name (a file in `src/train/config/`):

```bash
cargo run --bin train -- nano
```

Compute portfolio weights for the latest checkpoint:

```bash
cargo run --bin portfolio-weights -- NVDA,AAPL
```

Use a specific checkpoint folder:

```bash
cargo run --bin portfolio-weights -- NVDA,AAPL checkpoint/nano_20261212_162311
```

Use the `RUST_LOG` environment variable to set the log level. Example:

```bash
RUST_LOG=info cargo run --bin train -- nano
```

Valid levels: `error`, `warn`, `info`, `debug`, `trace`.

To filter logs for one module:

```bash
RUST_LOG=fin_at=trace cargo run --bin train -- nano
```

To run the tests:

```bash
cargo test
```

The tests download data and write it to the `./data` folder. This folder is
ignored by git.

Checkpoints are written to `./checkpoint`. The folder `checkpoint/latest`
points to the last finished run. This folder is ignored by git.

---

## Tech Stack Used

- Rust (edition 2024)
- Polars for data frames and Parquet files
- yfinance-rs for market data
- Tokio for async runtime
- Serde and serde-saphyr for YAML configuration
- env_logger and log for logging
- tch for tensors and the model

---
