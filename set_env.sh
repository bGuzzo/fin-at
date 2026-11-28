#!/usr/bin/env bash
export LIBTORCH="/opt/homebrew/opt/pytorch"
export DYLD_LIBRARY_PATH="${LIBTORCH}/lib${DYLD_LIBRARY_PATH:+:${DYLD_LIBRARY_PATH}}"
export RUST_LOG="info"
