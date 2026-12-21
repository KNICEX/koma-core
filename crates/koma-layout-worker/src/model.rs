//! ONNX sessions are initialized once per worker, outside the decoder.
use super::*;
use anyhow::anyhow;
use ndarray::{Array4, Axis};
use opencv::{core::Vec3b, imgcodecs};
use ort::{ep, session::Session, value::Tensor};
use std::{
    env,
    path::{Path, PathBuf},
};

pub struct Engine {
    layout: Session,
    ocr: Session,
    size: usize,
    tta: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Device {
    Auto,
    Cpu,
    #[cfg(not(target_os = "macos"))]
    Cuda,
    #[cfg(not(target_os = "macos"))]
    DirectML,
    #[cfg(target_os = "macos")]
    CoreML,
}

fn parse_device(value: &str) -> Result<Device> {
    match value.trim().to_ascii_lowercase().as_str() {
        "" | "auto" => Ok(Device::Auto),
        "cpu" => Ok(Device::Cpu),
        #[cfg(not(target_os = "macos"))]
        "cuda" => Ok(Device::Cuda),
        #[cfg(not(target_os = "macos"))]
        "directml" | "dml" => Ok(Device::DirectML),
        #[cfg(target_os = "macos")]
        "coreml" => Ok(Device::CoreML),
        #[cfg(target_os = "macos")]
        _ => anyhow::bail!("device must be auto, cpu or coreml on macOS"),
        #[cfg(not(target_os = "macos"))]
        _ => anyhow::bail!("device must be auto, cpu, cuda or directml"),
    }
}

/// Validate a worker device selection before starting the request loop.
pub fn validate_device(value: &str) -> Result<()> {
    parse_device(value).map(|_| ())
}

fn requested_device() -> Result<Device> {
    if let Ok(value) = std::env::var("KOMA_LAYOUT_DEVICE") {
        return parse_device(&value);
    }
    let path = std::env::current_exe()?.with_file_name("device.txt");
    let value = std::fs::read_to_string(path).unwrap_or_else(|_| "auto".to_owned());
    parse_device(&value)
}

fn executable_dir() -> Result<PathBuf> {
    Ok(env::current_exe()?
        .parent()
        .context("worker executable has no parent directory")?
        .to_owned())
}

#[cfg(target_os = "macos")]
fn runtime_path(_: Device) -> Result<PathBuf> {
    Ok(executable_dir()?.join("runtime/libonnxruntime.dylib"))
}

#[cfg(target_os = "macos")]
fn select_device(requested: Device) -> Result<Device> {
    Ok(match requested {
        Device::Auto => Device::CoreML,
        explicit => explicit,
    })
}

#[cfg(not(target_os = "macos"))]
fn runtime_path(device: Device) -> Result<PathBuf> {
    let root = executable_dir()?;
    let candidate = match device {
        Device::Cuda => return Ok(cuda_runtime_dir()?.join("onnxruntime.dll")),
        Device::DirectML => root.join("runtime/dml/onnxruntime.dll"),
        Device::Cpu | Device::Auto => {
            let dml = root.join("runtime/dml/onnxruntime.dll");
            if dml.is_file() {
                return Ok(dml);
            }
            root.join("onnxruntime.dll")
        }
    };
    if candidate.is_file() {
        return Ok(candidate);
    }
    if device == Device::DirectML {
        let legacy = root.join("DirectML.dll");
        let core = root.join("onnxruntime.dll");
        ensure!(
            legacy.is_file() && core.is_file(),
            "missing DirectML runtime beside {}",
            core.display()
        );
        return Ok(core);
    }
    ensure!(candidate.is_file(), "missing {}", candidate.display());
    Ok(candidate)
}

#[cfg(not(target_os = "macos"))]
fn cuda_runtime_dir() -> Result<PathBuf> {
    let root = executable_dir()?;
    let mut candidates = vec![root.join("runtime/cuda"), root];
    if let Some(paths) = env::var_os("KOMA_LAYOUT_CUDA_PATH") {
        candidates.extend(env::split_paths(&paths));
    }
    for candidate in candidates {
        if candidate.join("onnxruntime.dll").is_file()
            && candidate.join("onnxruntime_providers_cuda.dll").is_file()
        {
            return Ok(candidate);
        }
    }
    anyhow::bail!(
        "CUDA ONNX Runtime files were not found; place onnxruntime.dll and \
         onnxruntime_providers_cuda.dll beside the worker or set KOMA_LAYOUT_CUDA_PATH"
    )
}

#[cfg(not(target_os = "macos"))]
fn cuda_search_dirs(runtime_dir: &Path) -> Result<Vec<PathBuf>> {
    let mut dirs = vec![runtime_dir.to_owned()];
    if let Some(paths) = env::var_os("KOMA_LAYOUT_CUDA_PATH") {
        dirs.extend(env::split_paths(&paths));
    }
    Ok(dirs)
}

#[cfg(not(target_os = "macos"))]
fn configure_cuda_paths(runtime_dir: &Path) -> Result<()> {
    let paths = cuda_search_dirs(runtime_dir)?;
    env::set_var("PATH", env::join_paths(paths)?);
    Ok(())
}

#[cfg(not(target_os = "macos"))]
fn preload_cuda_dependency(name: &str, dirs: &[PathBuf]) -> Result<()> {
    for dir in dirs {
        let path = dir.join(name);
        if path.is_file() {
            return ort::util::preload_dylib(path).map_err(|error| anyhow!("{name}: {error}"));
        }
    }
    anyhow::bail!(
        "CUDA dependency {name} was not found beside the CUDA runtime or in KOMA_LAYOUT_CUDA_PATH"
    )
}

#[cfg(not(target_os = "macos"))]
fn probe_cuda() -> Result<PathBuf> {
    let runtime_dir = cuda_runtime_dir()?;
    let search_dirs = cuda_search_dirs(&runtime_dir)?;
    configure_cuda_paths(&runtime_dir)?;
    for name in [
        "cudart64_12.dll",
        "cublasLt64_12.dll",
        "cublas64_12.dll",
        "cufft64_11.dll",
        "cudnn64_9.dll",
        "cudnn_graph64_9.dll",
        "cudnn_ops64_9.dll",
        "cudnn_heuristic64_9.dll",
        "cudnn_adv64_9.dll",
        "cudnn_cnn64_9.dll",
        "cudnn_engines_precompiled64_9.dll",
        "cudnn_engines_runtime_compiled64_9.dll",
    ] {
        preload_cuda_dependency(name, &search_dirs)
            .with_context(|| format!("loading CUDA dependency {name}"))?;
    }
    Ok(runtime_dir)
}

#[cfg(not(target_os = "macos"))]
fn directml_runtime_available() -> bool {
    let root = match executable_dir() {
        Ok(root) => root,
        Err(_) => return false,
    };
    root.join("runtime/dml/onnxruntime.dll").is_file()
        || (root.join("onnxruntime.dll").is_file() && root.join("DirectML.dll").is_file())
}

#[cfg(not(target_os = "macos"))]
fn select_device(requested: Device) -> Result<Device> {
    if requested != Device::Auto {
        if requested == Device::Cuda {
            probe_cuda()?;
        }
        return Ok(requested);
    }
    match probe_cuda() {
        Ok(_) => {
            eprintln!("CUDA runtime is available");
            Ok(Device::Cuda)
        }
        Err(error) => {
            eprintln!("CUDA unavailable, trying DirectML: {error:#}");
            if directml_runtime_available() {
                Ok(Device::DirectML)
            } else {
                eprintln!("DirectML runtime is unavailable, using CPU");
                Ok(Device::Cpu)
            }
        }
    }
}

fn load(path: &Path, device: Device) -> Result<Session> {
    let mut builder = Session::builder()?
        .with_intra_threads(2)
        .map_err(|e| anyhow!("{e}"))?;
    #[cfg(target_os = "macos")]
    if device == Device::CoreML {
        // PP-OCRv5 uses MaxPool with ceil_mode and SAME padding, which MLProgram rejects.
        let coreml = ep::CoreML::default()
            .with_model_format(ep::coreml::ModelFormat::NeuralNetwork)
            .build()
            .error_on_failure();
        builder = builder
            .with_execution_providers([coreml])
            .map_err(|e| anyhow!("{e}"))?;
    }
    #[cfg(not(target_os = "macos"))]
    if device == Device::Cuda {
        let cuda = ep::CUDA::default()
            .with_conv_algorithm_search(ep::cuda::ConvAlgorithmSearch::Heuristic)
            .build()
            .error_on_failure();
        builder = builder
            .with_execution_providers([cuda])
            .map_err(|e| anyhow!("{e}"))?;
    } else if device == Device::DirectML {
        let dml = ep::DirectML::default()
            .with_device_filter(ep::directml::DeviceFilter::Gpu)
            .build()
            .error_on_failure();
        builder = builder
            .with_parallel_execution(false)
            .map_err(|e| anyhow!("{e}"))?
            .with_memory_pattern(false)
            .map_err(|e| anyhow!("{e}"))?
            .with_execution_providers([dml])
            .map_err(|e| anyhow!("{e}"))?;
    }
    let s = builder.commit_from_file(path)?;
    ensure!(
        s.inputs().len() == 1 && s.outputs().len() == 1,
        "expected one model input and output"
    );
    Ok(s)
}

fn load_pair(weights: &Path, ocr: &Path, device: Device) -> Result<(Session, Session)> {
    Ok((load(weights, device)?, load(ocr, device)?))
}

impl Engine {
    pub fn new(weights: &Path, ocr: &Path) -> Result<Self> {
        Self::new_with_device(weights, ocr, None)
    }
    pub fn new_with_device(weights: &Path, ocr: &Path, device: Option<&str>) -> Result<Self> {
        let requested = match device {
            Some(value) => parse_device(value)?,
            None => requested_device()?,
        };
        let device = select_device(requested)?;
        let runtime = runtime_path(device)?;
        #[cfg(not(target_os = "macos"))]
        if device == Device::DirectML {
            if let Some(path) = runtime.parent().map(|path| path.join("DirectML.dll")) {
                if path.is_file() {
                    ort::util::preload_dylib(path)?;
                }
            }
        }
        if cfg!(any(windows, target_os = "macos")) {
            ensure!(runtime.is_file(), "missing {}", runtime.display());
            ort::init_from(&runtime)?.commit();
        }
        let (layout, ocr) = match load_pair(weights, ocr, device) {
            Ok(pair) => pair,
            Err(error) if requested == Device::Auto && device != Device::Cpu => {
                eprintln!("{device:?} unavailable, falling back to CPU: {error:#}");
                load_pair(weights, ocr, Device::Cpu)?
            }
            Err(error) => {
                return Err(error).with_context(|| {
                    format!("loading models {} and {}", weights.display(), ocr.display())
                })
            }
        };
        let shape = layout.inputs()[0]
            .dtype()
            .tensor_shape()
            .context("invalid U-Net input")?;
        ensure!(
            shape.len() == 4
                && shape[0] == 1
                && shape[1] == 1
                && shape[2] == shape[3]
                && (32..=2048).contains(&shape[2]),
            "invalid U-Net input {shape:?}"
        );
        let size = shape[2] as usize;
        Ok(Self {
            layout,
            ocr,
            size,
            tta: false,
        })
    }
    /// Offline experiment only. Apply the same averaging to the page and local view.
    pub fn with_tta(mut self, enabled: bool) -> Self {
        self.tta = enabled;
        self
    }
    fn layout(&mut self, image: &Mat) -> Result<(Array2<f32>, Array2<f32>)> {
        let (edge, center) = self.forward(image)?;
        if !self.tta {
            return Ok((edge, center));
        }
        let mut turned = Mat::default();
        opencv::core::rotate(image, &mut turned, opencv::core::ROTATE_90_COUNTERCLOCKWISE)?;
        let (e, c) = self.forward(&turned)?;
        Ok((average(edge, e), average(center, c)))
    }
    fn forward(&mut self, image: &Mat) -> Result<(Array2<f32>, Array2<f32>)> {
        let n = self.size;
        let input = resize(image, n, n, imgproc::INTER_AREA)?;
        let data = input
            .data_typed::<u8>()?
            .iter()
            .map(|&v| v as f32 / 255.)
            .collect::<Vec<_>>();
        let output = self
            .layout
            .run(ort::inputs![Tensor::from_array(([1, 1, n, n], data))?])?;
        let (shape, data) = output[0].try_extract_tensor::<f32>()?;
        ensure!(
            shape[..] == [1, 2, n as i64, n as i64] && data.iter().all(|p| (0.0..=1.0).contains(p)),
            "invalid U-Net probabilities"
        );
        let make = |v: &[f32]| Array2::from_shape_vec((n, n), v.to_vec());
        Ok((make(&data[..n * n])?, make(&data[n * n..])?))
    }
    fn text(&mut self, image: &Mat) -> Result<Array2<f32>> {
        let ratio = 1024. / f64::from(image.cols().max(image.rows()));
        let size = |x: i32| 32 * ((f64::from(x) * ratio / 32.).round_ties_even() as usize).max(1);
        let (w, h) = (size(image.cols()), size(image.rows()));
        let input = resize(image, w, h, imgproc::INTER_LINEAR)?;
        let pixels = input.data_typed::<Vec3b>()?;
        let mut data = Array4::<f32>::zeros((1, 3, h, w));
        for (k, mut channel) in data.axis_iter_mut(Axis(1)).enumerate() {
            for (dst, p) in channel.iter_mut().zip(pixels) {
                *dst = (p[k] as f32 / 255. - [0.485, 0.456, 0.406][k]) / [0.229, 0.224, 0.225][k];
            }
        }
        let output = self.ocr.run(ort::inputs![Tensor::from_array(data)?])?;
        let (shape, values) = output[0].try_extract_tensor::<f32>()?;
        ensure!(
            shape[..] == [1, 1, h as i64, w as i64] && values.iter().all(|x| x.is_finite()),
            "invalid OCR output"
        );
        Ok(Array2::from_shape_vec((h, w), values.to_vec())?)
    }
    pub fn prepare(&mut self, path: &Path) -> Result<PreparedPage> {
        let started = Instant::now();
        let maps = self.predict(path)?;
        let ms = started.elapsed().as_secs_f64() * 1000.;
        let mut page = PreparedPage::from_maps(maps, |_, image| Ok(self.layout(&mat(image)?)?.0))?;
        page.page_ms = ms;
        Ok(page)
    }
    fn predict(&mut self, path: &Path) -> Result<Maps> {
        let bytes = std::fs::read(path).context("reading page")?;
        let buf = Mat::from_slice(&bytes)?;
        let gray = imgcodecs::imdecode(&buf, imgcodecs::IMREAD_GRAYSCALE)?;
        let bgr = imgcodecs::imdecode(&buf, imgcodecs::IMREAD_COLOR)?;
        ensure!(!gray.empty() && !bgr.empty(), "cannot decode page");
        let (edge, center) = self.layout(&gray)?;
        Ok(Maps {
            image: array(&gray)?,
            edge,
            center,
            text: self.text(&bgr)?,
        })
    }
}

fn average(mut direct: Array2<f32>, turned: Array2<f32>) -> Array2<f32> {
    direct += &turned.slice(s![..;-1,..]).t();
    direct *= 0.5;
    direct
}

#[cfg(test)]
mod device_tests {
    use super::*;

    #[test]
    fn empty_and_auto_select_automatic_mode() {
        assert_eq!(parse_device("").unwrap(), Device::Auto);
        assert_eq!(parse_device("auto").unwrap(), Device::Auto);
    }

    #[test]
    fn explicit_devices_are_supported() {
        assert_eq!(parse_device("CPU").unwrap(), Device::Cpu);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_device_selection() {
        assert_eq!(parse_device("CoreML").unwrap(), Device::CoreML);
        assert_eq!(select_device(Device::Auto).unwrap(), Device::CoreML);
        assert_eq!(select_device(Device::Cpu).unwrap(), Device::Cpu);
        assert!(validate_device("cuda").is_err());
        assert!(validate_device("directml").is_err());
        assert_eq!(
            runtime_path(Device::Cpu).unwrap(),
            executable_dir()
                .unwrap()
                .join("runtime/libonnxruntime.dylib")
        );
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn windows_device_selection() {
        assert!(validate_device("coreml").is_err());
        assert_eq!(parse_device("cuda").unwrap(), Device::Cuda);
        assert_eq!(parse_device("directml").unwrap(), Device::DirectML);
    }

    #[test]
    fn invalid_device_is_rejected() {
        assert!(validate_device("metal").is_err());
    }
}
#[test]
fn tta_restores_orientation() {
    let a = ndarray::arr2(&[[1., 2., 3.], [4., 5., 6.]]);
    let b = ndarray::arr2(&[[3., 6.], [2., 5.], [1., 4.]]);
    assert_eq!(average(a.clone(), b), a);
}
