# koma-core

**Comic page layout decoding runtime**

[简体中文](README.zh-CN.md)

## Project overview

`koma-core` is a Rust runtime for comic page layout decoding. It turns a comic page into panel polygons in the original image coordinate system. The runtime combines a layout U-Net, PaddleOCR text detection, geometric evidence and conservative path validation. It provides both a reusable decoder library and a long-lived JSON Lines worker.

The worker handles layout inference and post-processing, including both right-to-left (RTL) and left-to-right (LTR) reading orders. The caller selects the direction, crops images and persists business data.

## Processing pipeline

1. The layout model produces edge, center and text probability maps on a fixed decoder grid.
2. PaddleOCR detects text regions and supplies protected contours for the decoder.
3. Candidate gutters are proposed from whitespace, frame evidence and model responses.
4. The path planner evaluates straight paths and short detours around local interruptions.
5. Geometry, artwork, text and parent-region checks validate each candidate.
6. Accepted cuts recursively subdivide a region. A failed or ambiguous cut keeps the larger region intact.
7. The worker derives reading order from the committed split tree and returns integer polygons in original image coordinates with two index arrays.

## Post-processing principles

The decoder is deliberately conservative. A false split damages panel context, so keeping a slightly larger region is usually safer when the evidence is weak.

### Prefer a continuous, reliable gutter

Continuous whitespace and stable frame evidence receive more support than isolated weak strokes. A single thin mark or a small dense patch is not enough to split a scene by itself.

### Route around a local protrusion

When artwork interrupts an otherwise plausible gutter, the path planner may route around it. The detour must stay inside the parent region, remain short and retain enough visible support. If no safe route exists, the candidate is rejected.

![Detour around a local protrusion](docs/images/protrusion-detour.svg)

*Illustrative schematic. The green path is an accepted in-region detour.*

### Protect text regions

Detected text regions reserve a protected corridor. A line that crosses text inside a speech balloon or enclosed caption can be vetoed, including after slope calibration. This prevents a strong gutter from cutting a balloon or caption apart.

![OCR protected cut](docs/images/ocr-protected-cut.svg)

*Illustrative schematic. The right-hand path avoids the OCR-protected text region.*

### Keep shared objects together

If two candidate panels would divide one connected object or rely on the same unsupported boundary, validation rejects the boundary, keeps the current parent region and continues with other candidates.

When both sides have their own clear frame and gutter, sharing the same subject does not by itself block a split. Here, “merge” means keeping the common parent region. It does not create a new business-level panel entity.

![Shared object keeps a region together](docs/images/shared-object-merge.svg)

*Illustrative schematic. The shared object remains inside one parent region.*

### Prefer stable evidence over aggressive coverage

Candidates compete across orientations and calibrated alternatives. Stronger frame support, alignment and valid geometry win. An empty result is valid when no candidate can be justified.

## Example result

The image below explains the basic decision flow. It is an illustrative schematic, not a prediction from a specific comic page.

![Comic page layout overview](docs/images/panel-layout-overview-en.svg)

*Real responses contain integer points in source-image coordinates.*

## Repository layout

- `crates/koma-layout-worker/src/lib.rs` contains the reusable decoder library.
- `crates/koma-layout-worker/src/main.rs` contains the long-lived worker process.
- `crates/koma-layout-worker/src/decoder/` contains candidate search, scoring and validation.
- `crates/koma-layout-worker/src/routing/` contains straight-line and detour routing.
- `crates/koma-layout-worker/src/text.rs` contains OCR region preparation.
- `protocol/v1.md` documents the worker protocol.
- `models/segment/README.md` documents the bundled ONNX model files.
- `crates/koma-layout-worker/src/tests.rs` contains model-free decoder regression tests.

## Usage

Each package contains the worker, both ONNX models and the native libraries for its platform.

### macOS on Apple Silicon

The default `--device auto` tries Core ML first and falls back to CPU if model initialization fails.

Run this command from the extracted package directory, replacing `image` with a local image path.

```bash
printf '%s\n' '{"protocol_version":1,"id":17,"image":"/Users/me/books/page-001.png","threshold":0.02}' | \
  ./koma-layout-worker \
    models/segment/layout-unet.onnx \
    models/segment/PP-OCRv5_server_det.onnx \
    --device auto
```

To keep the worker running, start with the `./koma-layout-worker` line. As on Windows, send one JSON request per line and read one JSON response per line.

### Local builds and tests

On Apple Silicon, install the Xcode command line tools, Rust, CMake and Ninja. Run `./scripts/build-worker-macos.sh` from the repository root to run the tests and create `artifacts/koma-core-macos-arm64-local.zip`. The local build uses ad hoc signing and is not notarized.

These tests do not load ONNX models. They are useful for checking the Rust and native dependencies first.

```powershell
cargo test --manifest-path Cargo.toml --locked --no-default-features
```

### Start the worker

On Windows, run this command from the release package root. `--device auto` probes CUDA, then DirectML, then CPU.

```powershell
koma-layout-worker.exe `
  models/segment/layout-unet.onnx `
  models/segment/PP-OCRv5_server_det.onnx `
  --device auto `
  --inference-threads 1 `
  --postprocess-threads 2
```

The worker stays alive after startup. Write one UTF-8 JSON request per line to standard input and read one UTF-8 JSON response per line from standard output. Logs are written to standard error, so they do not mix with protocol output.

### Send one split request

This PowerShell example reads one comic page and returns its panel polygons. The `image` path must be accessible to the worker process. Returned points use the source image coordinate system.

```powershell
$request = @'
{"protocol_version":1,"id":17,"image":"D:/books/page-001.png","threshold":0.02}
'@

$request | .\koma-layout-worker.exe `
  .\models\segment\layout-unet.onnx `
  .\models\segment\PP-OCRv5_server_det.onnx `
  --device auto
```

The `body.panels` field contains the panel list. Each panel has a `points` array. `panels: []` means that no safe split was found. It is a valid result and does not indicate a worker failure.

The full request and response contract is in [`protocol/v1.md`](protocol/v1.md). Add `"debug": true` for PNG diagnostic layers and `"trace": true` for decoder events and timing. The worker accepts multiple requests in one process. Each request must occupy one line.

### Reading panels in order

Normal predictions include both `body.reading_order.rtl` and `body.reading_order.ltr`. Each contains zero-based indices into the unchanged `body.panels` array. To switch direction, use the other index array.

Both directions read rows from top to bottom. Where horizontal cuts align across columns, the worker finishes each row first. Beside a tall panel, stacked panels stay together. For example, suppose a two-row page has panels 0, 1, 2 from left to right at the top and 3, 4, 5 below. The orders are

```json
{"reading_order":{"rtl":[2,1,0,5,4,3],"ltr":[0,1,2,3,4,5]}}
```

After editing polygons, send `panels` in place of `image` to compute just the reading order. Start the worker with `--replay` to use this mode without models or replay files. Rust callers can also use `ReadingOrder::from_panels(&panels)`. Without the original splits the worker estimates groups from bounding boxes, so angled or overlapping panels may differ from the original prediction.

## Device and thread configuration

`--device` overrides `KOMA_LAYOUT_DEVICE`, which overrides `device.txt` beside the worker. The default is `auto`.

On macOS, use `auto`, `coreml` or `cpu`. Some operators may still run on CPU with `coreml`.

On Windows, use `auto`, `cpu`, `cuda` or `directml`. `auto` probes CUDA, then DirectML, then CPU. CUDA is searched under `runtime/cuda`, beside the worker and in the semicolon-separated directories in `KOMA_LAYOUT_CUDA_PATH`. DirectML files are bundled under `runtime/dml`.

`--inference-threads` and `--postprocess-threads` override `KOMA_LAYOUT_INFERENCE_THREADS` and `KOMA_LAYOUT_POSTPROCESS_THREADS`. Both values must be positive integers. Defaults are one inference worker and two post-processing workers.

## DirectML performance reference

The Windows release package includes the DirectML runtime, so CUDA does not need to be configured separately. Set the device explicitly when you want to use DirectML.

```powershell
--device directml
```

The following local reference used the Windows package in this repository, an NVIDIA GeForce RTX 5070 Ti Laptop GPU with 12 GB of VRAM and a simple 1600 × 2400 test image.

| Item | Reference |
| --- | --- |
| First request | About 1.2 seconds, including model loading and DirectML initialization |
| Warm single-page request | About 0.26 seconds |
| Additional VRAM used by the worker | About 1.5 GB, excluding VRAM already used by the system and other applications |
| Worker process memory | About 370 MB |

These figures are for sizing only. Page dimensions, text density, CPU, graphics driver and background VRAM use will change the result. DirectML accelerates layout and OCR inference. Image decoding, geometry checks and panel post-processing still run on the CPU.

### Threads and warm-up

Each inference worker owns its own model sessions. Models are loaded when the worker handles its first request, so the first request is usually slower. Reusing one long-lived worker avoids loading the models for every page.

Start with one inference worker on DirectML. Increasing `--inference-threads` creates more model sessions and uses more VRAM. It may increase throughput, but it can also add scheduling overhead and is not guaranteed to be faster.

`--postprocess-threads` affects decoding, path validation, polygon generation and reading order after inference. It does not replace inference workers. The default of one inference worker and two post-processing workers is a practical starting point for DirectML.

### Measuring your own workload

Add `"trace": true` to a request to receive decoder events and `total_ms`. Warm the worker with one page, then compare several pages with similar dimensions. Do not use the warm-up request as stable performance data.

Enabling `--tta` runs the layout model a second time on a rotated page and usually increases latency. It is intended for offline experiments rather than throughput-oriented processing.

## Models and release artifacts

The tracked model files are

- `models/segment/layout-unet.onnx`
- `models/segment/PP-OCRv5_server_det.onnx`

They are tracked with Git LFS and included in release packages. CUDA Provider, CUDA and cuDNN redistributables are supplied by users who need CUDA. Windows packages bundle DirectML and CPU support. macOS packages bundle Core ML and CPU support.

## Scope and limitations

- Reading order is inferred from layout. Column-first works such as side-by-side four-panel strips may need manual adjustment.
- The decoder is tuned for comic-page structure. It is not a general document-layout engine.
- OCR is used as geometric evidence and a protection signal. The worker does not return recognized text.
- A valid `panels: []` response means that no safe split was found.
- The diagrams in this README are conceptual SVGs. They explain the decisions and are not claims about a specific page prediction.

## GitHub Actions packages

Run **Build release** manually. A branch run uploads test ZIPs identified by the first 12 commit characters. To publish, select an existing tag such as `v1.2.3` or `v1.2.3-beta.1` (prerelease). Pushing a tag alone does nothing.

`windows-2025` (x64 GNU) and `macos-26` (Apple Silicon) both verify the two Git LFS models, run tests and exercise replay and CPU inference after extracting only the downstream files under `koma-core/`. Keep `scripts/worker-resources.json` aligned with the koodo-koma `extraResources` filters. macOS builds are ad hoc signed and not notarized.

After both builds pass, the workflow checks the tag commit and draft asset digests before publishing `koma-core-windows-x86_64-<tag>.zip`, `koma-core-macos-arm64-<tag>.zip` and `SHA256SUMS.txt`. Existing releases and drafts block retries. Inspect any failed draft manually. Download all three files and run `shasum -a 256 -c SHA256SUMS.txt` to verify.
