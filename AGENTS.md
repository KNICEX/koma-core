# koma-core working agreements

- Keep public worker input and output compatible with protocol v1 unless a new protocol version is documented and tested.
- Keep the library independent of koma business models. It returns pre-delivery polygons in original image coordinates.
- Keep model-free decoder tests and worker protocol tests in this repository.
- Keep reading order row-first. Return both RTL and LTR as zero-based
  permutations of the unchanged panel array. Use only committed splits for
  predictions and support model-free reordering of edited polygons.
- Use UTF-8 for Rust code and documentation.
- Do not commit build output, native SDK caches or frozen user data. Runtime ONNX
  models under `models/segment/` are tracked with Git LFS and are included in
  release packages.
- Keep the release runner pinned to a compatible Windows image. Cache Cargo,
  the native SDK and the Python environment, while allowing dependency changes
  to invalidate those caches.
- Keep worker device selection compatible. `--device auto|cpu|cuda|directml` overrides
  `KOMA_LAYOUT_DEVICE` and adjacent `device.txt`; auto must try CUDA, DirectML
  and CPU in that order.
- Keep CUDA discovery compatible. Search user-supplied CUDA ONNX Runtime files under
  `runtime/cuda`, beside the worker, and in the semicolon-separated `KOMA_LAYOUT_CUDA_PATH`
  directories. Keep bundled DirectML files under `runtime/dml`.
- Keep worker thread selection compatible. The --inference-threads and
  --postprocess-threads options override their corresponding KOMA_LAYOUT_*
  environment variables and require positive integers.
- Keep the OpenCV binding generator arguments and MinGW SDK pinned in
  `scripts/build-worker.ps1`; keep its Windows header compatibility flag when
  changing the compiler environment.

## Documentation conventions

- Keep user-facing README documentation in separate `README.md` and `README.zh-CN.md` files, with reciprocal language links and matching examples.
- Store repository-owned README diagrams under `docs/images/` as UTF-8 SVG files. Label conceptual diagrams as illustrative schematics and do not present them as measured model output.
