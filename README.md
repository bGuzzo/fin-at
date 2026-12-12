# Fin-AT

> Financial Autoregressive Transformer

---

## Overview

A Rust project to download financial data and store it as Parquet files.

This repo is a work in progress.

---

## Repo Structure

```
src/
  lib.rs                   Library root
  main.rs                  Binary entrypoint
  data/
    mod.rs                 Module declarations only
    data.rs                Data module entrypoint: refresh and get datasets
    config/
      data.yaml            Dataset and ticker configuration
    providers/
      config_prov.rs       YAML config provider
      parquet_prov.rs      Parquet read/write provider
      yfinace_prov.rs      yfinance data provider
    services/
      dataset_service.rs   Dataset loading service
      downloader_service.rs Dataset download service
  train/
    main.rs                Training binary entrypoint
    config_prov.rs         Training YAML config provider
    loop.rs                Training loop: forward, adaptive MSE, backward, update
    config/
      nano.yaml            Small config
      large.yaml           Large config
tests/
  data.rs                  Integration tests for the data module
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

---

## Tech Stack Used

- Rust (edition 2024)
- Polars for data frames and Parquet files
- yfinance-rs for market data
- Tokio for async runtime
- Serde and serde-saphyr for YAML configuration
- env_logger and log for logging

---