# koma-core

`koma-core` contains the Rust layout runtime used by koma. It provides the `koma_layout` decoder library and the `koma-layout-worker` JSON Lines process.

The runtime accepts an image path plus a layout threshold, runs the U-Net and PaddleOCR models, and returns pre-delivery panel polygons in original image coordinates. The release package includes the two ONNX files under `models/segment/`. Go remains responsible for recipes, delivery ordering, persistence and product APIs.

## Repository layout

- `crates/koma-layout-worker/src/lib.rs` contains the reusable decoder library.
- `crates/koma-layout-worker/src/main.rs` contains the long-lived worker process.
- `protocol/v1.md` documents the worker protocol.
- `crates/koma-layout-worker/src/tests.rs` contains model-free decoder regression tests.

## Local checks

The decoder tests do not require model files or ONNX Runtime. They require the native OpenCV and GEOS dependencies used by the crate.

```powershell
cargo test --manifest-path Cargo.toml --locked --no-default-features
```

The inference worker needs the two ONNX files and the runtime DLLs beside the executable. The worker starts as follows.

```powershell
koma-layout-worker.exe models/segment/layout-unet.onnx models/segment/PP-OCRv5_server_det.onnx --device auto --inference-threads 1 --postprocess-threads 2
```

The optional `--device` argument accepts `auto`, `cpu`, `cuda` or `directml`. In `auto`, the worker probes CUDA first, then uses DirectML, then CPU. `cpu` forces CPU, `cuda` requires a compatible CUDA runtime, and `directml` requires the bundled DirectML runtime. The command-line argument takes precedence over `KOMA_LAYOUT_DEVICE` and the adjacent `device.txt`. When `--device` is omitted, the existing selection order remains `KOMA_LAYOUT_DEVICE`, adjacent `device.txt`, then `auto`.

Use `--replay` with frozen `.bin` inputs for offline decision comparisons.

The --inference-threads option controls the number of model inference workers and --postprocess-threads controls the number of decoder workers. Both values must be positive integers and take precedence over KOMA_LAYOUT_INFERENCE_THREADS and KOMA_LAYOUT_POSTPROCESS_THREADS. If neither form is set, the defaults are 1 inference worker and 2 post-processing workers.

## Releases

`.github/workflows/build-release.yml` runs on manual dispatch and `v*` tags. It tests the decoder, builds the Windows worker with its OpenCV and ONNX Runtime DLLs, and uploads a release archive. The archive contains the worker executable, runtime files and protocol documentation.

The release package contains the DirectML runtime and CPU support files. CUDA Provider, CUDA and cuDNN DLLs are supplied by users who need CUDA. The worker searches for them under `runtime/cuda`, beside the executable, and in the directories listed in `KOMA_LAYOUT_CUDA_PATH` separated by semicolons. It falls back to DirectML and CPU when those files are unavailable. DirectML files are bundled under `runtime/dml`.
