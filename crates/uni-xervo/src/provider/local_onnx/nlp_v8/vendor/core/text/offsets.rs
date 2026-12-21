// SPDX-License-Identifier: Apache-2.0
//! Offsets in the three string units the bindings use.
//!
//! The core works in UTF-8 byte offsets. Each binding reports offsets in its
//! own native unit (design section 6): bytes in Rust, code points in Python,
//! UTF-16 code units in JavaScript. [`OffsetMap`] converts between them for
//! one text in `O(log n)` per offset after an `O(n)` build.

use crate::provider::local_onnx::nlp_v8::vendor::core::error::{Error, Result};

/// A string unit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Unit {
    /// UTF-8 bytes (Rust `&str` indices).
    Byte,
    /// Unicode scalar values (Python `str` indices).
    CodePoint,
    /// UTF-16 code units (JavaScript string indices).
    Utf16,
}

/// Offset conversions for one text.
#[derive(Debug, Clone)]
pub struct OffsetMap {
    /// Byte offset of every code point, plus the text length at the end.
    bytes: Vec<usize>,
    /// UTF-16 offset of every code point, plus the UTF-16 length at the end.
    utf16: Vec<usize>,
}

impl OffsetMap {
    /// Builds the map for `text`.
    pub fn new(text: &str) -> Self {
        let n = text.chars().count();
        let mut bytes = Vec::with_capacity(n + 1);
        let mut utf16 = Vec::with_capacity(n + 1);
        let mut u = 0usize;
        for (b, c) in text.char_indices() {
            bytes.push(b);
            utf16.push(u);
            u += c.len_utf16();
        }
        bytes.push(text.len());
        utf16.push(u);
        Self { bytes, utf16 }
    }

    /// Length of the text in `unit`.
    pub fn len(&self, unit: Unit) -> usize {
        match unit {
            Unit::Byte => *self.bytes.last().unwrap_or(&0),
            Unit::CodePoint => self.bytes.len() - 1,
            Unit::Utf16 => *self.utf16.last().unwrap_or(&0),
        }
    }

    /// True for the empty text.
    pub fn is_empty(&self) -> bool {
        self.bytes.len() == 1
    }

    /// Converts `offset` from `from` to `to`. Fails if `offset` is past the
    /// end or not on a code point boundary in `from`.
    pub fn convert(&self, offset: usize, from: Unit, to: Unit) -> Result<usize> {
        let cp = match from {
            Unit::CodePoint if offset < self.bytes.len() => offset,
            Unit::CodePoint => return Err(out_of_range(offset, from)),
            Unit::Byte => self
                .bytes
                .binary_search(&offset)
                .map_err(|_| out_of_range(offset, from))?,
            Unit::Utf16 => self
                .utf16
                .binary_search(&offset)
                .map_err(|_| out_of_range(offset, from))?,
        };
        Ok(match to {
            Unit::CodePoint => cp,
            Unit::Byte => self.bytes[cp],
            Unit::Utf16 => self.utf16[cp],
        })
    }
}

fn out_of_range(offset: usize, unit: Unit) -> Error {
    Error::Input(format!(
        "offset {offset} is not a {unit:?} boundary of the text"
    ))
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    fn utf16_slice(text: &str, s: usize, e: usize) -> String {
        let units: Vec<u16> = text.encode_utf16().collect();
        String::from_utf16(&units[s..e]).unwrap()
    }

    #[test]
    fn mixed_widths() {
        let t = "a\u{e9}\u{4e2d}\u{1f600}b";
        let m = OffsetMap::new(t);
        assert_eq!(m.len(Unit::CodePoint), 5);
        assert_eq!(m.len(Unit::Byte), 1 + 2 + 3 + 4 + 1);
        assert_eq!(m.len(Unit::Utf16), 1 + 1 + 1 + 2 + 1);
        assert_eq!(m.convert(4, Unit::CodePoint, Unit::Utf16).unwrap(), 5);
        assert_eq!(m.convert(6, Unit::Byte, Unit::CodePoint).unwrap(), 3);
        assert!(
            m.convert(2, Unit::Byte, Unit::CodePoint).is_err(),
            "inside a code point"
        );
        assert!(
            m.convert(4, Unit::Utf16, Unit::Byte).is_err(),
            "inside a surrogate pair"
        );
        assert!(
            m.convert(6, Unit::CodePoint, Unit::Byte).is_err(),
            "past the end"
        );
    }

    proptest! {
        /// Any code-point range slices the same text in all three units.
        #[test]
        fn same_slice_in_every_unit(text in "\\PC{0,40}", a in 0usize..64, b in 0usize..64) {
            let m = OffsetMap::new(&text);
            let n = m.len(Unit::CodePoint);
            let (s, e) = (a.min(b) % (n + 1), a.max(b) % (n + 1));
            let (s, e) = (s.min(e), s.max(e));
            let by_cp: String = text.chars().skip(s).take(e - s).collect();
            let (bs, be) = (m.convert(s, Unit::CodePoint, Unit::Byte).unwrap(),
                            m.convert(e, Unit::CodePoint, Unit::Byte).unwrap());
            let (us, ue) = (m.convert(s, Unit::CodePoint, Unit::Utf16).unwrap(),
                            m.convert(e, Unit::CodePoint, Unit::Utf16).unwrap());
            prop_assert_eq!(&text[bs..be], by_cp.as_str());
            prop_assert_eq!(utf16_slice(&text, us, ue), by_cp);
        }

        /// Conversions round-trip through every unit.
        #[test]
        fn round_trips(text in "\\PC{0,40}", a in 0usize..64) {
            let m = OffsetMap::new(&text);
            let cp = a % (m.len(Unit::CodePoint) + 1);
            for unit in [Unit::Byte, Unit::Utf16] {
                let x = m.convert(cp, Unit::CodePoint, unit).unwrap();
                prop_assert_eq!(m.convert(x, unit, Unit::CodePoint).unwrap(), cp);
            }
        }
    }
}
