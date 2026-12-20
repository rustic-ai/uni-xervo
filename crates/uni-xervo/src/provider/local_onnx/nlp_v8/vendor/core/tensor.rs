// SPDX-License-Identifier: Apache-2.0
//! Owned tensors exchanged with the backend.
//!
//! The core needs a handful of dtypes and no linear algebra beyond one matrix
//! product, so tensors are plain row-major vectors. They cross into
//! JavaScript as typed arrays.

use half::f16;

use crate::provider::local_onnx::nlp_v8::vendor::core::error::{Error, Result};

/// Element type of a tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    /// 32-bit float.
    F32,
    /// 16-bit float.
    F16,
    /// 64-bit signed integer.
    I64,
    /// 32-bit signed integer.
    I32,
    /// Boolean.
    Bool,
}

/// Row-major tensor storage.
#[derive(Debug, Clone, PartialEq)]
#[allow(missing_docs)]
pub enum TensorData {
    F32(Vec<f32>),
    F16(Vec<f16>),
    I64(Vec<i64>),
    I32(Vec<i32>),
    Bool(Vec<bool>),
}

impl TensorData {
    /// Number of elements.
    pub fn len(&self) -> usize {
        match self {
            Self::F32(v) => v.len(),
            Self::F16(v) => v.len(),
            Self::I64(v) => v.len(),
            Self::I32(v) => v.len(),
            Self::Bool(v) => v.len(),
        }
    }

    /// True when there are no elements.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Element type.
    pub fn dtype(&self) -> DType {
        match self {
            Self::F32(_) => DType::F32,
            Self::F16(_) => DType::F16,
            Self::I64(_) => DType::I64,
            Self::I32(_) => DType::I32,
            Self::Bool(_) => DType::Bool,
        }
    }
}

/// A shaped tensor. The element count always matches the shape.
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    shape: Vec<usize>,
    data: TensorData,
}

impl Tensor {
    /// A tensor from little-endian bytes of `dtype` (`float32`, `float16`,
    /// `int64`, `int32` or `bool`, one byte each), the form tensors take at
    /// every binding boundary.
    pub fn from_le_bytes(dtype: &str, shape: Vec<usize>, b: &[u8]) -> Result<Self> {
        fn chunks<const N: usize, T>(b: &[u8], f: fn([u8; N]) -> T) -> Result<Vec<T>> {
            let (whole, rest) = b.as_chunks::<N>();
            if !rest.is_empty() {
                return Err(Error::Tensor(format!(
                    "{} bytes are not a whole number of {N}-byte elements",
                    b.len()
                )));
            }
            Ok(whole.iter().map(|c| f(*c)).collect())
        }
        let data = match dtype {
            "float32" => TensorData::F32(chunks(b, f32::from_le_bytes)?),
            "float16" => TensorData::F16(chunks(b, f16::from_le_bytes)?),
            "int64" => TensorData::I64(chunks(b, i64::from_le_bytes)?),
            "int32" => TensorData::I32(chunks(b, i32::from_le_bytes)?),
            "bool" => TensorData::Bool(b.iter().map(|&x| x != 0).collect()),
            other => return Err(Error::Tensor(format!("unsupported dtype `{other}`"))),
        };
        Self::new(shape, data)
    }

    /// The dtype name and little-endian bytes ([`Tensor::from_le_bytes`]).
    pub fn to_le_bytes(&self) -> (&'static str, Vec<u8>) {
        match self.data() {
            TensorData::F32(v) => ("float32", v.iter().flat_map(|x| x.to_le_bytes()).collect()),
            TensorData::F16(v) => ("float16", v.iter().flat_map(|x| x.to_le_bytes()).collect()),
            TensorData::I64(v) => ("int64", v.iter().flat_map(|x| x.to_le_bytes()).collect()),
            TensorData::I32(v) => ("int32", v.iter().flat_map(|x| x.to_le_bytes()).collect()),
            TensorData::Bool(v) => ("bool", v.iter().map(|&x| u8::from(x)).collect()),
        }
    }

    /// Builds a tensor, checking that `data` has as many elements as `shape` implies.
    pub fn new(shape: Vec<usize>, data: TensorData) -> Result<Self> {
        let expected: usize = shape.iter().product();
        if expected != data.len() {
            return Err(Error::Tensor(format!(
                "shape {shape:?} needs {expected} elements, got {}",
                data.len()
            )));
        }
        Ok(Self { shape, data })
    }

    /// Shape, outermost dimension first.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Element type.
    pub fn dtype(&self) -> DType {
        self.data.dtype()
    }

    /// Storage.
    pub fn data(&self) -> &TensorData {
        &self.data
    }

    /// Takes the storage.
    pub fn into_data(self) -> TensorData {
        self.data
    }

    /// The elements as float32: float32 as is, float16 widened (exactly).
    pub fn f32s(&self) -> Result<std::borrow::Cow<'_, [f32]>> {
        match &self.data {
            TensorData::F32(v) => Ok(std::borrow::Cow::Borrowed(v)),
            TensorData::F16(v) => Ok(std::borrow::Cow::Owned(
                v.iter().map(|x| x.to_f32()).collect(),
            )),
            d => Err(Error::Tensor(format!(
                "expected floats, got {:?}",
                d.dtype()
            ))),
        }
    }

    /// The elements as int64: int64 as is, int32 widened.
    pub fn i64s(&self) -> Result<std::borrow::Cow<'_, [i64]>> {
        match &self.data {
            TensorData::I64(v) => Ok(std::borrow::Cow::Borrowed(v)),
            TensorData::I32(v) => Ok(std::borrow::Cow::Owned(
                v.iter().map(|&x| i64::from(x)).collect(),
            )),
            d => Err(Error::Tensor(format!(
                "expected integers, got {:?}",
                d.dtype()
            ))),
        }
    }

    /// Size of the last dimension (1 for a scalar).
    pub fn last_dim(&self) -> usize {
        self.shape.last().copied().unwrap_or(1)
    }

    /// An int64 tensor.
    pub fn i64(shape: Vec<usize>, v: Vec<i64>) -> Result<Self> {
        Self::new(shape, TensorData::I64(v))
    }

    /// A float32 tensor.
    pub fn f32(shape: Vec<usize>, v: Vec<f32>) -> Result<Self> {
        Self::new(shape, TensorData::F32(v))
    }

    /// A boolean tensor.
    pub fn bool(shape: Vec<usize>, v: Vec<bool>) -> Result<Self> {
        Self::new(shape, TensorData::Bool(v))
    }

    /// Rows `a..b` of the first axis.
    pub fn rows(&self, a: usize, b: usize) -> Result<Self> {
        let n = self.shape.first().copied().unwrap_or(0);
        if a > b || b > n {
            return Err(Error::Tensor(format!("rows {a}..{b} of {n}")));
        }
        let w: usize = self.shape.iter().skip(1).product();
        let (i, j) = (a * w, b * w);
        let data = match &self.data {
            TensorData::F32(v) => TensorData::F32(v[i..j].to_vec()),
            TensorData::F16(v) => TensorData::F16(v[i..j].to_vec()),
            TensorData::I64(v) => TensorData::I64(v[i..j].to_vec()),
            TensorData::I32(v) => TensorData::I32(v[i..j].to_vec()),
            TensorData::Bool(v) => TensorData::Bool(v[i..j].to_vec()),
        };
        let mut shape = self.shape.clone();
        if let Some(f) = shape.first_mut() {
            *f = b - a;
        }
        Self::new(shape, data)
    }

    /// This tensor placed at the origin of a tensor of `shape` (each axis at
    /// least as long as this one's), the rest filled with `fill` (as the
    /// dtype: `fill != 0` for booleans).
    pub fn embed(&self, shape: &[usize], fill: i64) -> Result<Self> {
        if shape.len() != self.shape.len() || shape.iter().zip(&self.shape).any(|(a, b)| a < b) {
            return Err(Error::Tensor(format!(
                "cannot embed {:?} in {shape:?}",
                self.shape
            )));
        }
        if shape == self.shape.as_slice() {
            return Ok(self.clone());
        }
        let ranges: Vec<std::ops::Range<usize>> = self.shape.iter().map(|&n| 0..n).collect();
        let n: usize = shape.iter().product();
        macro_rules! put {
            ($v:expr, $fill:expr) => {{
                let mut out = vec![$fill; n];
                for_each_index(shape, &ranges, |i, d| out[d] = $v[i]);
                out
            }};
        }
        #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
        let data = match &self.data {
            TensorData::F32(v) => TensorData::F32(put!(v, fill as f32)),
            TensorData::F16(v) => TensorData::F16(put!(v, f16::from_f32(fill as f32))),
            TensorData::I64(v) => TensorData::I64(put!(v, fill)),
            TensorData::I32(v) => TensorData::I32(put!(v, fill as i32)),
            TensorData::Bool(v) => TensorData::Bool(put!(v, fill != 0)),
        };
        Self::new(shape.to_vec(), data)
    }

    /// The sub-tensor at `ranges`, one per axis (missing trailing axes: whole).
    pub fn slice(&self, ranges: &[std::ops::Range<usize>]) -> Result<Self> {
        let mut r: Vec<std::ops::Range<usize>> = ranges.to_vec();
        r.extend(self.shape.iter().skip(ranges.len()).map(|&n| 0..n));
        if r.len() != self.shape.len()
            || r.iter()
                .zip(&self.shape)
                .any(|(x, &n)| x.start > x.end || x.end > n)
        {
            return Err(Error::Tensor(format!(
                "slice {ranges:?} of {:?}",
                self.shape
            )));
        }
        let shape: Vec<usize> = r.iter().map(|x| x.end - x.start).collect();
        macro_rules! take {
            ($v:expr) => {{
                let mut out = Vec::with_capacity(shape.iter().product());
                for_each_index(&self.shape, &r, |_, d| out.push($v[d]));
                out
            }};
        }
        let data = match &self.data {
            TensorData::F32(v) => TensorData::F32(take!(v)),
            TensorData::F16(v) => TensorData::F16(take!(v)),
            TensorData::I64(v) => TensorData::I64(take!(v)),
            TensorData::I32(v) => TensorData::I32(take!(v)),
            TensorData::Bool(v) => TensorData::Bool(take!(v)),
        };
        Self::new(shape, data)
    }

    /// `parts` joined along the first axis (same dtype and trailing shape).
    pub fn concat_rows(parts: &[Self]) -> Result<Self> {
        let first = parts
            .first()
            .ok_or_else(|| Error::Tensor("nothing to concatenate".into()))?;
        let tail = first.shape.get(1..).unwrap_or(&[]);
        let mut n = 0;
        for t in parts {
            if t.shape.get(1..).unwrap_or(&[]) != tail || t.dtype() != first.dtype() {
                return Err(Error::Tensor("concatenating unlike tensors".into()));
            }
            n += t.shape.first().copied().unwrap_or(0);
        }
        macro_rules! join {
            ($v:ident) => {
                TensorData::$v(
                    parts
                        .iter()
                        .flat_map(|t| match &t.data {
                            TensorData::$v(x) => x.iter().copied(),
                            _ => [].iter().copied(),
                        })
                        .collect(),
                )
            };
        }
        let data = match first.dtype() {
            DType::F32 => join!(F32),
            DType::F16 => join!(F16),
            DType::I64 => join!(I64),
            DType::I32 => join!(I32),
            DType::Bool => join!(Bool),
        };
        let mut shape = first.shape.clone();
        if let Some(f) = shape.first_mut() {
            *f = n;
        }
        Self::new(shape, data)
    }
}

/// Calls `f(source, dest)` for every index of the box `ranges` in row-major
/// order: `source` counts within the box, `dest` is the flat index of the
/// same position in a tensor of shape `outer`. Used both ways: `embed`
/// (box = the small tensor at the origin of `outer`) and `slice` (box =
/// the part of `outer` taken; `source` there is the outer index).
fn for_each_index(
    outer: &[usize],
    ranges: &[std::ops::Range<usize>],
    mut f: impl FnMut(usize, usize),
) {
    let rank = outer.len();
    if ranges.iter().any(|r| r.start >= r.end) {
        return;
    }
    let mut strides = vec![1usize; rank];
    for k in (0..rank.saturating_sub(1)).rev() {
        strides[k] = strides[k + 1] * outer[k + 1];
    }
    let mut idx: Vec<usize> = ranges.iter().map(|r| r.start).collect();
    let mut count = 0usize;
    loop {
        let flat: usize = idx.iter().zip(&strides).map(|(i, s)| i * s).sum();
        f(count, flat);
        count += 1;
        let mut k = rank;
        loop {
            if k == 0 {
                return;
            }
            k -= 1;
            idx[k] += 1;
            if idx[k] < ranges[k].end {
                break;
            }
            idx[k] = ranges[k].start;
        }
    }
}

/// Graph inputs or outputs, by name, in the order the graph declares them.
pub type NamedTensors = Vec<(String, Tensor)>;

#[cfg(test)]
mod tests {
    #[test]
    fn embed_and_slice_round_trip() {
        let t = Tensor::i64(vec![1, 2, 3], vec![1, 2, 3, 4, 5, 6]).unwrap();
        let e = t.embed(&[1, 3, 4], -1).unwrap();
        assert_eq!(
            e.i64s().unwrap().as_ref(),
            &[1, 2, 3, -1, 4, 5, 6, -1, -1, -1, -1, -1]
        );
        assert_eq!(e.slice(&[0..1, 0..2, 0..3]).unwrap(), t);
        assert_eq!(
            e.slice(&[0..1, 1..2]).unwrap().i64s().unwrap().as_ref(),
            &[4, 5, 6, -1]
        );
        let b = Tensor::bool(vec![1, 1], vec![true]).unwrap();
        assert_eq!(
            b.embed(&[1, 2], 0).unwrap().data(),
            &TensorData::Bool(vec![true, false])
        );
    }

    #[test]
    fn rows_and_concat_round_trip() {
        let t = Tensor::f32(vec![3, 2], vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]).unwrap();
        let a = t.rows(0, 1).unwrap();
        let b = t.rows(1, 3).unwrap();
        assert_eq!(b.shape(), &[2, 2]);
        assert_eq!(Tensor::concat_rows(&[a, b]).unwrap(), t);
        assert!(t.rows(2, 4).is_err());
    }

    use super::*;

    #[test]
    fn shape_must_match_element_count() {
        assert!(Tensor::new(vec![2, 3], TensorData::I64(vec![0; 6])).is_ok());
        assert!(Tensor::new(vec![2, 3], TensorData::I64(vec![0; 5])).is_err());
        let scalar = Tensor::new(vec![], TensorData::F32(vec![1.0])).unwrap();
        assert_eq!(scalar.dtype(), DType::F32);
    }
}
