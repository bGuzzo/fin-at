# Fin-AT

> Financial Autoregressive Transformer

---

## Overview

A Rust project to download financial data and store it as Parquet files.

This repo is a work in progress.

---

## How To Use It

Use the `RUST_LOG` environment variable to set the log level. Example:

```bash
RUST_LOG=info cargo run
```

Valid levels: `error`, `warn`, `info`, `debug`, `trace`.

To filter logs for one module:

```bash
RUST_LOG=fin_at=trace cargo run
```

---