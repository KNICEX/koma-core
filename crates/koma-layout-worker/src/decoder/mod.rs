//! Shared vocabulary for one recursive partition.
mod candidates;
mod page;
mod region;
mod scoring;
mod search;
mod selection;
mod trace;
mod validation;
pub(crate) use trace::Trace;

use crate::{
    evidence::{bands::*, directions, profiles, SourceView},
    geometry::*,
    routing::Route,
    *,
};
use search::Phase;
use Kind::*;

#[derive(Copy, Clone, Debug, PartialEq)]
pub enum Kind {
    Blank,
    Interrupted,
    Frame,
    Broken,
    Fitted,
    SourceGap,
    Center,
    Ridge,
    Margin,
    Channel,
}
#[derive(Copy, Clone, Debug)]
pub struct Line {
    pub kind: Kind,
    pub offset: f64,
    pub slope: f64,
    pub support: f64,
    pub tone: Option<u8>,
}
impl Line {
    pub fn row(kind: Kind, row: usize, support: f64, tone: Option<u8>) -> Self {
        Self {
            kind,
            offset: row as f64,
            slope: 0.,
            support,
            tone,
        }
    }
    fn directional(self) -> bool {
        self.kind == Frame
    }
    pub fn at(self, x: f64) -> f64 {
        self.offset + self.slope * x
    }
}
pub struct Page<'a> {
    pub image: &'a Array2<u8>,
    pub gray: &'a Array2<u8>,
    pub edge: Array2<f32>,
    pub ink: Array2<bool>,
    pub centers: Array2<bool>,
    pub text: Array2<bool>,
    pub boxes: &'a [text::Text],
    pub curve: Option<&'a crop::Curve>,
    pub scale: Pt,
    pub margin: Option<u8>,
    pub spans: [std::cell::OnceCell<Span>; 2],
    pub nearby: [Array2<f32>; 2],
    directions: [Vec<(f64, f64)>; 2],
}

pub struct Region<'a> {
    pub page: &'a Page<'a>,
    pub shape: &'a Geometry,
    pub mask: Array2<u8>,
    pub boxes: Vec<&'a text::Text>,
    pub curve: Option<&'a crop::Curve>,
    pub bounds: [usize; 4],
}
pub struct Axis<'a> {
    pub v: bool,
    pub x: usize,
    pub y: usize,
    pub w: usize,
    pub h: usize,
    pub edge: ArrayView2<'a, f32>,
    pub ink: Array2<bool>,
    pub light: Array2<bool>,
    pub core: Array2<bool>,
    pub visible: Array2<bool>,
    pub raw: Vec<f64>,
    pub bands: Bands,
    pub src: SourceView<'a>,
    pub reserved: Vec<Reservation>,
    pub passages: Vec<Line>,
}
struct Cut {
    parts: [Geometry; 2],
    points: Ring,
    quality: f64,
    line: Line,
    axis: usize,
}
