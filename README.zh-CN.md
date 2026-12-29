# koma-core

**面向漫画的分镜布局解析运行时**

[English](README.md)

## 项目简介

`koma-core` 是一个用 Rust 编写的漫画分镜布局运行时。它把漫画页面解析成原图坐标系中的分镜多边形，结合布局 U-Net、PaddleOCR 文字检测、几何证据和路径验证，同时提供可复用的 decoder 库和常驻的 JSON Lines worker 进程。

项目负责分镜布局推理和后处理，同时给出从右到左（RTL）和从左到右（LTR）两种阅读顺序。调用方选择阅读方向，负责裁剪图片和保存业务数据。

## 处理流程

1. 布局模型在固定的 decoder 网格上生成边缘、中心和文字概率图。
2. PaddleOCR 检测文字区域，并为 decoder 提供需要保护的文字轮廓。
3. 根据留白、边框证据和模型响应生成候选分割缝。
4. 对直线路径以及绕过局部阻断的短路径进行规划。
5. 从几何、画面内容、文字和父区域约束几个方面验证候选路径。
6. 通过验证的分割会递归细分当前区域。分割失败或证据不足时，保留更大的区域。
7. worker 根据最终生效的分割树推导阅读顺序，返回原图坐标系中的整数多边形和两组索引。

## 后处理原则

decoder 的判断偏保守。漫画中的误切会破坏分镜上下文，因此在证据不充分时，保留一个稍大的区域通常比切出错误分镜更安全。

### 优先寻找连续、可靠的分割缝

连续留白和稳定的边框证据优先于孤立的弱笔画。单独一条细线或一小块密集纹理，不足以触发分割。

### 局部突出时优先绕行

如果画面内容只在局部突出到原本合理的分割缝中，路径规划器会尝试绕过突出物。绕行路径必须留在父区域内部，增加的长度不能过大，同时还要保留足够的可见支撑。如果找不到安全路径，就放弃这条候选分割线。

![局部突出绕行](docs/images/protrusion-detour.svg)

*原理示意图。绿色路径表示在父区域内接受的绕行。*

### 文字区域需要保护

检测到的文字区域会保留一条保护通道。穿过气泡内文字或封闭字幕的分割线可以被否决，即使后续进行斜率校准，也会继续拦截这类路径。这样可以避免把对白气泡或字幕切开。

![OCR 保护分割](docs/images/ocr-protected-cut.svg)

*原理示意图。右图路径绕开了 OCR 保护区域。*

### 共享物体时不要强行切开

如果两个候选分镜会把同一个连通物体切成两半，或者边界没有足够的独立证据，验证阶段会拒绝这条边界，保留当前父区域，然后继续尝试其他候选。

只有当两侧各自具备清晰边框和分割缝时，共享同一个主体才不会阻止切分。这里说的“合并”是保留共同父区域，并不是替业务系统生成新的分镜实体。

![共享物体保持在同一区域](docs/images/shared-object-merge.svg)

*原理示意图。共享物体被保留在一个父区域中。*

### 稳定证据优先于激进覆盖

候选会在不同方向和校准结果之间竞争。边框支撑、对齐程度和几何合法性更强的候选优先。没有任何候选足够可靠时，返回空分镜列表是合法结果。

## 示例效果

下面的图片用于说明分割决策的基本方式，属于原理示意图，不代表某一张具体页面的真实推理结果。

![漫画页分镜布局示意](docs/images/panel-layout-overview-zh.svg)

*真实响应中的点是原图坐标系中的整数点。*

## 使用方法

每个平台的压缩包都包含 worker、两个 ONNX 模型和运行所需的原生库。

### macOS（Apple Silicon）

默认的 `--device auto` 优先使用 Core ML 推理。如果模型初始化失败，worker 会自动回退到 CPU。

在解压目录中执行以下命令，将 `image` 换成本地图片路径。

```bash
printf '%s\n' '{"protocol_version":1,"id":17,"image":"/Users/me/books/page-001.png","threshold":0.02}' | \
  ./koma-layout-worker \
    models/segment/layout-unet.onnx \
    models/segment/PP-OCRv5_server_det.onnx \
    --device auto
```

需要常驻运行时，从 `./koma-layout-worker` 那一行开始执行。和 Windows 版一样，每行输入一条 JSON 请求，读取一条 JSON 响应。

### 本地构建和测试

在 Apple Silicon Mac 上，安装 Xcode 命令行工具、Rust、CMake 和 Ninja 后，在仓库根目录运行 `./scripts/build-worker-macos.sh`。脚本会运行测试并生成 `artifacts/koma-core-macos-arm64-local.zip`。本地包使用 ad hoc 签名，未经 Apple 公证。

这组测试不加载 ONNX 模型，适合先确认 Rust 和原生依赖已经配置好。

```powershell
cargo test --manifest-path Cargo.toml --locked --no-default-features
```

### 启动 worker

在 Windows 发布包根目录执行下面的命令。`--device auto` 会依次尝试 CUDA、DirectML 和 CPU。

```powershell
koma-layout-worker.exe `
  models/segment/layout-unet.onnx `
  models/segment/PP-OCRv5_server_det.onnx `
  --device auto `
  --inference-threads 1 `
  --postprocess-threads 2
```

worker 进程启动后会持续运行。从标准输入逐行写入一条 UTF-8 JSON 请求，就会从标准输出得到一条 UTF-8 JSON 响应。日志写到标准错误，因此不会混入协议输出。

### 发送一次分割请求

下面的 PowerShell 示例会读取一张漫画页面，并返回分镜多边形。`image` 路径必须能被 worker 进程访问，返回的点位于这张原图的坐标系中。

```powershell
$request = @'
{"protocol_version":1,"id":17,"image":"D:/books/page-001.png","threshold":0.02}
'@

$request | .\koma-layout-worker.exe `
  .\models\segment\layout-unet.onnx `
  .\models\segment\PP-OCRv5_server_det.onnx `
  --device auto
```

响应中的 `body.panels` 是分镜列表，每个分镜包含一个 `points` 数组。`panels: []` 表示这张页面没有找到足够安全的分割，不代表 worker 发生了错误。

请求和响应协议详见 [`protocol/v1.md`](protocol/v1.md)。需要调试图层时加入 `debug: true`，需要解码过程和耗时信息时加入 `trace: true`。worker 支持连续发送多条请求，每条请求必须独占一行。

### 按阅读顺序访问分镜

普通分割请求会同时返回 `body.reading_order.rtl` 和 `body.reading_order.ltr`。两者都是从 0 开始的 `body.panels` 索引，原数组顺序保持不变。切换方向时只需换一组索引。

两种方向都按行从上往下读。相邻列的横向分割线对齐时，优先读完一整行。遇到跨行大格时，旁边上下排列的小格作为一组连续阅读。例如，两行三列的页面，假设 `panels` 上排从左到右为 0、1、2，下排为 3、4、5，返回的顺序如下。

```json
{"reading_order":{"rtl":[2,1,0,5,4,3],"ltr":[0,1,2,3,4,5]}}
```

手工调整多边形后，可以用 `panels` 替代请求中的 `image`，只计算阅读顺序。此模式可用 `--replay` 启动，无需模型或回放文件。Rust 调用方也可使用 `ReadingOrder::from_panels(&panels)`。没有原始分割树时，会根据外接矩形估算分组，斜切或重叠的分镜可能与原预测顺序不同。

## 设备和线程配置

设备配置优先级从高到低依次为 `--device`、`KOMA_LAYOUT_DEVICE`、worker 旁边的 `device.txt`，默认使用 `auto`。

macOS 支持 `auto`、`coreml` 和 `cpu`。指定 `coreml` 时，部分算子仍可能在 CPU 上运行。

Windows 支持 `auto`、`cpu`、`cuda` 和 `directml`。`auto` 依次尝试 CUDA、DirectML 和 CPU。CUDA 会搜索 `runtime/cuda`、worker 所在目录以及 `KOMA_LAYOUT_CUDA_PATH` 中以分号分隔的目录。DirectML 文件位于 `runtime/dml`。

`--inference-threads` 和 `--postprocess-threads` 会覆盖对应的 `KOMA_LAYOUT_*` 环境变量，且必须是正整数。默认分别为 1 个推理 worker 和 2 个后处理 worker。

## 性能说明

### DirectML 参考表现

Windows 发布包已经包含 DirectML 运行时，不需要另外配置 CUDA。启动时指定下面的参数即可使用 GPU 推理。

```powershell
--device directml
```

下面是一组本地参考值。测试使用仓库内的 Windows 发布包、NVIDIA GeForce RTX 5070 Ti Laptop GPU（12 GB 显存）和一张 1600 × 2400 像素的简单测试图。

| 项目 | 参考值 |
| --- | --- |
| 首次请求 | 约 1.2 秒，包含模型加载和 DirectML 初始化 |
| worker 预热后的单页请求 | 约 0.26 秒 |
| worker 额外显存占用 | 约 1.5 GB，不包含系统和其他程序已经占用的显存 |
| worker 进程内存 | 约 370 MB |

这些数字用于帮助估算机器配置，不是固定性能承诺。页面尺寸、文字数量、CPU、显卡驱动和后台显存占用都会改变结果。DirectML 加速的是布局模型和 OCR 模型，图片解码、几何判断和分镜后处理仍然使用 CPU。

### 线程和预热

每个 inference worker 都会维护自己的一组模型会话。worker 进程启动后，第一次处理请求时才会加载模型，因此首次请求通常会明显更慢。持续复用同一个 worker，可以避免每张图片重复初始化模型。

DirectML 下建议先使用 1 个 inference worker。增加 `--inference-threads` 会同时增加模型会话和显存占用，未必能换来更高吞吐。确认显存余量和实际耗时后，再考虑增加线程数。

`--postprocess-threads` 影响模型推理之后的解码、路径验证、多边形生成和阅读顺序计算，不能替代 inference worker。默认的 1 个推理 worker 和 2 个后处理 worker 可以作为 DirectML 的起点。

### 自己测量

给请求加入 `"trace": true`，响应会包含解码事件和 `total_ms`。建议让 worker 先处理一张预热图片，再连续发送多张尺寸相近的页面，最后比较后续请求的耗时。预热请求不适合直接作为稳定性能数据。

如果启用 `--tta`，布局模型会额外运行一次旋转页面推理，通常会增加耗时。它更适合离线实验，不适合追求吞吐的常规处理。

## 范围和限制

- 阅读顺序根据版面推导。双列四格等按列阅读的作品可能需要调用方调整顺序。
- decoder 主要针对漫画页面结构调优，不是通用文档版面引擎。
- OCR 只参与几何判断和文字保护，worker 不返回识别出的文字。
- `panels: []` 表示没有找到足够安全的分割。
- README 中的图片是用于解释决策的概念 SVG，不代表某一张具体页面的真实推理结果。

## GitHub Actions 打包

手动运行 **Build release**。选择分支时仅上传以提交 SHA 前 12 位标识的测试 ZIP。发布时选择已有标签，例如 `v1.2.3` 或 `v1.2.3-beta.1`（预发布）。单独推送标签不会触发发布。

`windows-2025`（x64 GNU）和 `macos-26`（Apple Silicon）均校验两个 Git LFS 模型并运行测试，再仅解压 `koma-core/` 下的下游所需文件，验证 replay 和 CPU 真推理。请保持 `scripts/worker-resources.json` 与 koodo-koma 的 `extraResources` 过滤清单一致。macOS 包使用 ad hoc 签名，未经 Apple 公证。

双端成功后，工作流核对标签提交和草稿附件摘要，再发布 `koma-core-windows-x86_64-<tag>.zip`、`koma-core-macos-arm64-<tag>.zip` 和 `SHA256SUMS.txt`。已有发布或草稿会阻止重试，失败后请人工检查残留草稿。下载全部三个文件后可运行 `shasum -a 256 -c SHA256SUMS.txt` 校验。
