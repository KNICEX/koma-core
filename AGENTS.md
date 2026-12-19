# koma-core working agreements

- Keep public worker input and output compatible with protocol v1 unless a new protocol version is documented and tested.
- Keep the library independent of koma business models. It returns pre-delivery polygons in original image coordinates.
- Keep model-free decoder tests and worker protocol tests in this repository.
- Keep training, product APIs, recipes, reading order and persistence in the `koma` repository.
- Use UTF-8 for Rust code and documentation.
- Do not commit build output, native SDK caches or frozen user data. Runtime ONNX
  models under `models/segment/` are tracked with Git LFS and are included in
  release packages.
- Keep the release runner pinned to a compatible Windows image. Cache Cargo,
  the native SDK and the Python environment, while allowing dependency changes
  to invalidate those caches.
- Keep the OpenCV binding generator arguments and MinGW SDK pinned in
  `scripts/build-worker.ps1`; keep its Windows header compatibility flag when
  changing the compiler environment.
