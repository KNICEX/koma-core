//! Optional preview layers in the decode grid.
use super::*;
#[derive(Serialize)]
pub struct Layer {
    pub name: String,
    pub width: usize,
    pub height: usize,
    pub encoding: &'static str,
    pub data: String,
}
fn png(name: &str, pixels: &Mat) -> Result<Layer> {
    use base64::Engine as _;
    let mut data = opencv::core::Vector::new();
    opencv::imgcodecs::imencode_def(".png", pixels, &mut data)?;
    Ok(Layer {
        name: name.to_owned(),
        width: pixels.cols() as usize,
        height: pixels.rows() as usize,
        encoding: "png",
        data: base64::engine::general_purpose::STANDARD.encode(data.as_slice()),
    })
}
impl PreparedPage {
    pub(super) fn layers(&self, rings: &[Ring], offline: bool) -> Result<Vec<Layer>> {
        let Self {
            gray,
            edge,
            boxes,
            curve,
            ..
        } = self;
        let mut accepted = Array2::zeros((N, N));
        for ring in rings {
            paint(&mut accepted, ring, false, true, 255., 4)?
        }
        let mut overlay = Mat::default();
        imgproc::cvt_color_def(&mat(gray.view())?, &mut overlay, imgproc::COLOR_GRAY2BGR)?;
        for t in boxes.iter().filter(|t| !t.enclosed) {
            imgproc::polylines(
                &mut overlay,
                &contour(&t.ring),
                true,
                opencv::core::Scalar::new(0., 122., 255., 0.),
                2,
                imgproc::LINE_8,
                0,
            )?;
        }
        let mut layers = vec![
            png("边界概率", &mat(edge.mapv(|x| (x * 255.) as u8).view())?)?,
            png("采纳的分镜边界", &mat(accepted.view())?)?,
            png("PaddleOCR 文字保护区", &overlay)?,
        ];
        if let Some(c) = curve {
            layers.push(png(
                "局部复核通过的前景",
                &mat(c.mask.mapv(|x| x * 255).view())?,
            )?)
        }

        if offline {
            let heat = |label: &str, data: &Array2<f32>| {
                png(label, &mat(data.mapv(|x| (x * 255.) as u8).view())?)
            };
            layers.push(heat("中心概率", &self.center)?);
            layers.push(heat("文字概率", &self.maps.text)?);
            if let Some((_, local)) = &self.local {
                layers.push(heat("局部边界概率", local)?);
            }
        }
        Ok(layers)
    }
}
