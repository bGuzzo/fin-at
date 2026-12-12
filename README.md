# Fin-AT

```
███████╗██╗███╗   ██╗       █████╗ ████████╗
██╔════╝██║████╗  ██║      ██╔══██╗╚══██╔══╝
█████╗  ██║██╔██╗ ██║█████╗███████║   ██║
██╔══╝  ██║██║╚██╗██║╚════╝██╔══██║   ██║
██║     ██║██║ ╚████║      ██║  ██║   ██║
╚═╝     ╚═╝╚═╝  ╚═══╝      ╚═╝  ╚═╝   ╚═╝
```

Financial autoregressive transformer, written in Rust.

[![Version](https://img.shields.io/badge/version-1.0.0-blue.svg)](https://github.com/bGuzzo/fin-at/releases)
[![Rust](https://img.shields.io/badge/Rust-000000.svg?logo=rust&logoColor=white)](https://www.rust-lang.org)
[![tch](https://img.shields.io/badge/tch-EE4C2C.svg?logo=pytorch&logoColor=white)](https://github.com/LaurentMazare/tch-rs)
[![Polars](https://img.shields.io/badge/Polars-CD792C.svg?logo=polars&logoColor=white)](https://pola.rs)
[![Tokio](https://img.shields.io/badge/Tokio-000000.svg?logo=tokio&logoColor=white)](https://tokio.rs)
[![Yahoo Finance](https://img.shields.io/badge/Yahoo%20Finance-6001D2.svg?logo=yahoo&logoColor=white)](https://github.com/gramistella/yfinance-rs)
[![Serde](https://img.shields.io/badge/Serde-D96E00.svg)](https://serde.rs)
[![macOS](https://img.shields.io/badge/macOS-000000.svg?logo=apple&logoColor=white)](https://www.apple.com/macos)

---

## Overview

Fin-AT downloads daily market data, trains a transformer, and computes
portfolio weights. The goal is one small model that reads past prices and
returns a weight for each ticker.

### Fin-AT Model

Fin-AT is a time-series adaptation of a transformer. Input is OHLCV columns.
The activation function is [GaussianGLU](src/model/gaussian_glu.rs). Attention
uses [RoPE](https://arxiv.org/abs/2104.09864) and
[KV norm](https://arxiv.org/abs/2302.05442).

The model has no time encoding. Candles are projected into latent space, and
[RoPE](https://arxiv.org/abs/2104.09864) supplies the position signal.

The network reads `120` past days and predicts `45` new candles at one time.
It adds `45` learned latent tokens on top of the encoded history.

Training uses [adaptive MSE](https://arxiv.org/abs/2512.02012). This loss
smooths the price swings of financial data over the full `45`-session OHLCV
matrix.

### Portfolio Simulation

The validation metric is the ROI of a simulated portfolio. This metric selects
the best model. Every `45` sessions, the code gives more capital to each
position.

A weight gives the share of a ticker. The weights come from the expected
returns:

$$
w_i =
\begin{cases}
\dfrac{\max(r_i,\, 0)}{\displaystyle\sum_{k} \max(r_k,\, 0)} & \text{if } r_i > 0 \\[6pt]
0 & \text{otherwise}
\end{cases}
$$

Here `r_i` is the forecast return of ticker `i`. Only positive returns get
weight. The sum of all weights is 1.

---

### Entrypoints

The repo has three entrypoints:

- `refresh-data` downloads the market data to `./data`.
- `train` trains a model and writes a checkpoint folder.
- `portfolio-weights` loads a checkpoint and prints the weights.

---

## Loss vs Profit Chart

![Training chart](assets/image.svg)

*Nano run. Tickers: NVDA, AAPL. Data: 1 day. Train: 2003-01-01 to
2023-12-31. Test: 2024-01-01 to 2026-12-31. Epochs: 100. Config: d_model 64,
depth 4, heads 4, batch 8, stride 15. Best train MSE 1.211 at epoch 98. Best
test MSE 1.263 at epoch 57. Best profit 36.75 at epoch 54. Oracle 40.80. Each
run writes the real chart to `checkpoint/latest/training.svg`.*

---

## Repo Structure

```
fin-at/
├── Cargo.toml          Package manifest: three binaries, dependencies
├── set_env.sh          Exports LIBTORCH and DYLD_LIBRARY_PATH
├── assets/             README images
├── src/
│   ├── lib.rs          Crate root: declares all modules
│   ├── common/         Shared code: encode, decode, defaults, output, weights
│   ├── data/           Market data download and storage (refresh-data)
│   ├── model/          Transformer: block, attention, GLU, RoPE, init
│   ├── thc_dataset/    Dataset windows and batches
│   ├── simulator/      Portfolio simulation and oracle return
│   ├── train/          Train loop, configs, checkpoint bundle, SVG chart
│   └── portfolio_util/ Inference: predict returns, print weights
└── tests/              Integration tests
```

---

## How To Use It

```bash
# Clone the repo
git clone https://github.com/bGuzzo/fin-at.git
cd fin-at

# Install Rust and libtorch, then build
# set_env.sh shows one macOS setup with Homebrew
source set_env.sh
cargo build --release

# Download the market data to ./data
cargo run --bin refresh-data

# Train a model. The argument is a config name from src/train/config/
cargo run --bin train -- nano

# Print weights with the latest checkpoint
cargo run --bin portfolio-weights -- NVDA,AAPL

# Print weights with a given checkpoint folder
cargo run --bin portfolio-weights -- NVDA,AAPL checkpoint/nano_20261212_162311

# Set the log level with RUST_LOG
RUST_LOG=info cargo run --bin train -- nano

# Run the tests
cargo test
```

---

## Tech Stack Used

- Rust, edition 2024
- tch and libtorch for tensors and the model
- Polars for data frames and Parquet files
- yfinance-rs for market data
- Tokio for async runtime
- Serde and serde-saphyr for YAML configuration
- env_logger and log for logging
