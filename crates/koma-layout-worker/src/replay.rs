//! Offline fixture reader. Production requests cannot override model outputs.
use super::*;
use std::{
    io::{BufRead, Read, Write},
    path::Path,
};
fn matrix<T: opencv::core::DataType + Copy>(input: &mut impl Read) -> Result<Array2<T>> {
    let mut dims = [0u8; 8];
    input.read_exact(&mut dims)?;
    let rows = i32::from_le_bytes(dims[..4].try_into()?);
    let cols = i32::from_le_bytes(dims[4..].try_into()?);
    ensure!(
        rows > 0 && cols > 0 && i64::from(rows) * i64::from(cols) <= 100_000_000,
        "invalid fixture shape"
    );
    let mut data = Mat::zeros(rows, cols, T::opencv_type())?.to_mat()?;
    input.read_exact(data.data_bytes_mut()?)?;
    array(&data)
}
pub(crate) type Crop = ([usize; 4], Array2<f32>);
fn load(path: &std::path::Path) -> Result<(Maps, Option<Crop>)> {
    let mut input = std::io::BufReader::new(std::fs::File::open(path)?);
    let maps = Maps {
        image: matrix(&mut input)?,
        edge: matrix(&mut input)?,
        center: matrix(&mut input)?,
        text: matrix(&mut input)?,
    };
    ensure!(
        maps.edge.dim() == maps.center.dim(),
        "mismatched probability maps"
    );
    let crop = if input.fill_buf()?.is_empty() {
        None
    } else {
        let mut rect = [0; 4];
        for v in &mut rect {
            let mut bytes = [0; 4];
            input.read_exact(&mut bytes)?;
            *v = u32::from_le_bytes(bytes) as usize;
        }
        Some((rect, matrix(&mut input)?))
    };
    Ok((maps, crop))
}

fn write_matrix<T: opencv::core::DataType + Copy>(
    out: &mut impl Write,
    data: &Array2<T>,
) -> Result<()> {
    out.write_all(&i32::try_from(data.nrows())?.to_le_bytes())?;
    out.write_all(&i32::try_from(data.ncols())?.to_le_bytes())?;
    out.write_all(mat(data.view())?.data_bytes()?)?;
    Ok(())
}
impl PreparedPage {
    pub fn freeze(&self, path: &Path) -> Result<()> {
        let mut out = std::io::BufWriter::new(std::fs::File::create_new(path)?);
        write_matrix(&mut out, &self.maps.image)?;
        for m in [&self.maps.edge, &self.maps.center, &self.maps.text] {
            write_matrix(&mut out, m)?;
        }
        if let Some((rect, local)) = &self.local {
            for &x in rect {
                out.write_all(&u32::try_from(x)?.to_le_bytes())?;
            }
            write_matrix(&mut out, local)?;
        }
        out.flush()?;
        Ok(())
    }
    pub fn replay(path: &Path) -> Result<Self> {
        let (maps, crop) = load(path)?;
        let has_crop = crop.is_some();
        let mut page = Self::from_maps(maps, |rect, _| {
            let (expected, local) = crop.context("unexpected local crop in replay")?;
            ensure!(
                rect == expected,
                "crop changed from {expected:?} to {rect:?}"
            );
            Ok(local)
        })?;
        ensure!(
            page.local.is_some() == has_crop,
            "missing local crop in replay"
        );
        page.crop_ms = 0.;
        Ok(page)
    }
}
