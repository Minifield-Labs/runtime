/// Sorted, disjoint inclusive byte ranges.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct ByteSet {
    ranges: Vec<(u8, u8)>,
}

impl ByteSet {
    pub(crate) fn single(byte: u8) -> Self {
        Self {
            ranges: vec![(byte, byte)],
        }
    }

    pub(crate) fn from_ranges(mut ranges: Vec<(u8, u8)>) -> Self {
        ranges.sort_unstable();
        let mut merged: Vec<(u8, u8)> = Vec::with_capacity(ranges.len());
        for (lo, hi) in ranges {
            if lo > hi {
                continue;
            }
            if let Some(last) = merged.last_mut()
                && lo <= last.1.saturating_add(1)
            {
                if hi > last.1 {
                    last.1 = hi;
                }
                continue;
            }
            merged.push((lo, hi));
        }
        Self { ranges: merged }
    }

    pub(crate) fn from_bytes(bytes: &[u8]) -> Self {
        Self::from_ranges(bytes.iter().map(|&b| (b, b)).collect())
    }

    pub(crate) fn union(&self, other: &Self) -> Self {
        let mut ranges = self.ranges.clone();
        ranges.extend_from_slice(&other.ranges);
        Self::from_ranges(ranges)
    }

    pub(crate) fn contains(&self, byte: u8) -> bool {
        self.ranges.iter().any(|&(lo, hi)| lo <= byte && byte <= hi)
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.ranges.is_empty()
    }
}
