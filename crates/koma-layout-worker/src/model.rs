//! ONNX sessions are initialized once per worker, outside the decoder.
use super::*;
use anyhow::anyhow;
use ndarray::{Array4, Axis};
use opencv::{core::Vec3b, imgcodecs};
use ort::{ep, session::Session, value::Tensor};
use std::path::Path;

pub struct Engine {
    layout: Session,
    ocr: Session,
    size: usize,
    tta: bool,
}
fn load(path: &Path) -> Result<Session> {
    let mut builder = Session::builder()?
        .with_intra_threads(2)
        .map_err(|e| anyhow!("{e}"))?;
    let cuda = match std::env::var("KOMA_LAYOUT_DEVICE").as_deref() {
        Ok("cpu") => false,
        Ok("cuda") => true,
        Err(_) | Ok("") => {
            std::fs::read_to_string(std::env::current_exe()?.with_file_name("device.txt"))
                .is_ok_and(|s| s.trim() == "cuda")
        }
        _ => anyhow::bail!("KOMA_LAYOUT_DEVICE must be cpu or cuda"),
    };
    if cuda {
        let cuda = ep::CUDA::default()
            .with_conv_algorithm_search(ep::cuda::ConvAlgorithmSearch::Heuristic)
            .build()
            .error_on_failure();
        builder = builder
            .with_execution_providers([cuda])
            .map_err(|e| anyhow!("{e}"))?;
    }
    let s = builder.commit_from_file(path)?;
    ensure!(
        s.inputs().len() == 1 && s.outputs().len() == 1,
        "expected one model input and output"
    );
    Ok(s)
}
impl Engine {
    pub fn new(weights: &Path, ocr: &Path) -> Result<Self> {
        let runtime = std::env::current_exe()?.with_file_name("onnxruntime.dll");
        if cfg!(windows) {
            ensure!(runtime.is_file(), "missing {}", runtime.display());
            ort::init_from(runtime)?.commit();
        }
        let layout = load(weights).with_context(|| format!("loading {}", weights.display()))?;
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
            ocr: load(ocr).context("loading PaddleOCR")?,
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
#[test]
fn tta_restores_orientation() {
    let a = ndarray::arr2(&[[1., 2., 3.], [4., 5., 6.]]);
    let b = ndarray::arr2(&[[3., 6.], [2., 5.], [1., 4.]]);
    assert_eq!(average(a.clone(), b), a);
}
