# koma-core working agreements

- Keep public worker input and output compatible with protocol v1 unless a new protocol version is documented and tested.
- Keep the library independent of koma business models. It returns pre-delivery polygons in original image coordinates.
- Keep model-free decoder tests and worker protocol tests in this repository.
- Keep training, product APIs, recipes, reading order and persistence in the `koma` repository.
- Use UTF-8 for Rust code and documentation.
- Do not commit build output, native SDK caches, ONNX weights or frozen user data.
