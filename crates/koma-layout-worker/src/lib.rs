//! Page segmentation. Inference, frozen replay and caller-supplied maps all
//! produce the same immutable page for decoding at one or more thresholds.
mod crop;
mod decoder;
mod diagnostics;
mod evidence;
mod geometry;
#[cfg(feature = "inference")]
mod model;
mod reading_order;
mod replay;
mod routing;
mod text;
mod vision;

use anyhow::{ensure, Context, Result};
use geos::{Geom, Geometry};
use ndarray::{s, Array2, ArrayView2};
use opencv::{imgproc, prelude::*};
use serde::Serialize;
use std::time::Instant;
use vision::*;

pub use diagnostics::Layer;
#[cfg(feature = "inference")]
pub use model::{validate_device, Engine};
pub use reading_order::ReadingOrder;
pub const GRID_SIZE: usize = 768;
const N: usize = GRID_SIZE;
pub type Pt = [f64; 2];
pub type Ring = Vec<Pt>;
const LAST: f64 = (N - 1) as f64;
const DEPTH: usize = 58;
const R: usize = 8;
fn scale_for<T>(a: &Array2<T>) -> Pt {
    [LAST / a.ncols() as f64, LAST / a.nrows() as f64]
}
fn round(x: f64) -> usize {
    x.round_ties_even() as usize
}

/// Original grayscale pixels and unthresholded, single-channel model outputs.
pub struct Maps {
    pub image: Array2<u8>,
    pub edge: Array2<f32>,
    pub center: Array2<f32>,
    pub text: Array2<f32>,
}
pub struct PreparedPage {
    maps: Maps,
    local: Option<replay::Crop>,
    gray: Array2<u8>,
    edge: Array2<f32>,
    center: Array2<f32>,
    boxes: Vec<text::Text>,
    curve: Option<crop::Curve>,
    page_ms: f64,
    crop_ms: f64,
}
#[derive(Debug, Serialize, serde::Deserialize, PartialEq)]
pub struct Point {
    pub x: i32,
    pub y: i32,
}
#[derive(Debug, Serialize, serde::Deserialize, PartialEq)]
pub struct Panel {
    pub points: Vec<Point>,
}
#[derive(Serialize)]
pub struct Prediction {
    pub panels: Vec<Panel>,
    pub reading_order: ReadingOrder,
    pub diagnostics: Vec<Layer>,
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    pub trace: Option<DecodeTrace>,
}
#[derive(Serialize)]
pub struct DecodeTrace {
    pub events: Vec<serde_json::Value>,
    pub grid: Vec<Ring>,
    pub crop_rect: Option<[usize; 4]>,
    pub page_inference_ms: f64,
    pub crop_inference_ms: f64,
    pub decode_ms: f64,
}
#[derive(Default, Clone, Copy)]
pub struct Options {
    pub debug: bool,
    pub trace: bool,
}
fn grid(m: &Array2<f32>) -> Result<Array2<f32>> {
    array(&resize(&mat(m.view())?, N, N, imgproc::INTER_LINEAR)?)
}

impl PreparedPage {
    /// The callback runs at most once, and only if an ambiguous contour needs a second view.
    pub fn from_maps(
        maps: Maps,
        predict: impl FnOnce([usize; 4], ArrayView2<'_, u8>) -> Result<Array2<f32>>,
    ) -> Result<Self> {
        ensure!(
            !maps.image.is_empty()
                && !maps.edge.is_empty()
                && !maps.text.is_empty()
                && maps.edge.dim() == maps.center.dim(),
            "invalid page or map dimensions"
        );
        let edge = grid(&maps.edge)?;
        let center = grid(&maps.center)?;
        let gray = array(&resize(
            &mat(maps.image.view())?,
            N,
            N,
            imgproc::INTER_AREA,
        )?)?;
        let boxes = text::detect(&maps.text, &maps.image)?;

        let mut local = None;
        let mut crop_ms = 0.;
        let curve = crop::confirm(&edge, &gray, &maps.image, &boxes, |rect, image| {
            let start = Instant::now();
            let result = predict(rect, image)?;
            crop_ms = start.elapsed().as_secs_f64() * 1000.;
            ensure!(!result.is_empty(), "empty crop edge map");
            local = Some((rect, result.clone()));
            Ok(result)
        })?;
        Ok(Self {
            maps,
            local,
            gray,
            edge,
            center,
            boxes,
            curve,
            page_ms: 0.,
            crop_ms,
        })
    }
    pub fn image_size(&self) -> [usize; 2] {
        [self.maps.image.ncols(), self.maps.image.nrows()]
    }
    fn page(&self, threshold: f64) -> Result<decoder::Page<'_>> {
        ensure!((0.0..=1.0).contains(&threshold), "invalid edge threshold");
        decoder::Page::new(
            &self.maps.image,
            &self.gray,
            &self.edge,
            &self.center,
            &self.boxes,
            self.curve.as_ref(),
            threshold,
        )
    }
    /// Pre-projection polygons for offline scoring. No trace or PNG encoding.
    pub fn decode_grid(&self, threshold: f64) -> Result<Vec<Ring>> {
        let (rings, _) = self
            .page(threshold)?
            .decode(&decoder::Trace::new(false, false))?;
        Ok(rings)
    }
    pub fn decode(&self, threshold: f64, options: Options) -> Result<Prediction> {
        let start = Instant::now();
        let page = self.page(threshold)?;
        let events = decoder::Trace::new(options.trace, options.debug);
        let (rings, tree) = page.decode(&events)?;
        let reading_order = tree.reading_order();
        let decode_ms = start.elapsed().as_secs_f64() * 1000.;
        let panels = rings
            .iter()
            .map(|ring| Panel {
                points: geometry::project(ring, page.scale)
                    .into_iter()
                    .map(|[x, y]| Point {
                        x: x as i32,
                        y: y as i32,
                    })
                    .collect(),
            })
            .collect();
        let diagnostics = if options.debug {
            self.layers(&rings, options.trace)?
        } else {
            Vec::new()
        };
        let trace = events.finish().map(|events| DecodeTrace {
            events,
            grid: rings,
            crop_rect: self.local.as_ref().map(|(rect, _)| *rect),
            page_inference_ms: self.page_ms,
            crop_inference_ms: self.crop_ms,
            decode_ms,
        });
        Ok(Prediction {
            panels,
            reading_order,
            diagnostics,
            trace,
        })
    }
}

#[cfg(test)]
mod tests;
