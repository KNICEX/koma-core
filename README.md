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
koma-layout-worker.exe models/segment/layout-unet.onnx models/segment/PP-OCRv5_server_det.onnx
```

The default release package is CPU-only. Set `KOMA_LAYOUT_DEVICE=cuda` only when the package has the CUDA ONNX Runtime provider and its CUDA/cuDNN DLLs, or use the local `scripts/build-worker.ps1` build with the GPU Python environment. The worker also reads an adjacent `device.txt` when the environment variable is unset.

Use `--replay` with frozen `.bin` inputs for offline decision comparisons.

## Releases

`.github/workflows/build-release.yml` runs on manual dispatch and `v*` tags. It tests the decoder, builds the Windows worker with its OpenCV and ONNX Runtime DLLs, and uploads a release archive. The archive contains the worker executable, runtime files and protocol documentation.

The workflow packages the CPU runtime. CUDA packaging remains available through the local Windows build script when the CUDA ONNX Runtime and driver are installed.
