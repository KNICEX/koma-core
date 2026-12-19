# Runtime models

The release package contains the ONNX files used by `koma-layout-worker`.

## Layout model

`layout-unet.onnx` is the Koma U-Net layout model exported from the project training checkpoint.

SHA-256

```text
BFA4E329203A42CFC597815828F053A36AE28041CC7ECB8E9AAB941DB73B81F5
```

## OCR model

`PP-OCRv5_server_det.onnx` is the PaddlePaddle PP-OCRv5 server text detection model. The upstream model card identifies it as Apache-2.0.

Source

<https://huggingface.co/PaddlePaddle/PP-OCRv5_server_det_onnx>

SHA-256

```text
10803475A591F7DC623E24670FB5752EC94D39A1F8CF069AAC1B6F0CE19CFC85
```
