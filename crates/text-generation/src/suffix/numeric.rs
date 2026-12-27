use super::TokenId;
use std::ops::Range;

const DIGITS: usize = 20; // longest u64 decimal
const MAX_SEPARATOR: usize = 128;

#[derive(Clone, Copy)]
struct Field {
    value: u64,
    width: usize,
    padded: bool,
}

impl Field {
    fn parse(ids: &[TokenId], base: TokenId) -> Option<Self> {
        if ids.len() > DIGITS {
            return None;
        }
        let value = ids.iter().try_fold(0u64, |v, &id| {
            v.checked_mul(10)?.checked_add(u64::from(id - base))
        })?;
        Some(Self {
            value,
            width: ids.len(),
            padded: ids.len() > 1 && ids[0] == base,
        })
    }
}

#[derive(Default)]
pub(super) struct Progression {
    start: Option<usize>,
    last: Option<Field>,
    end: usize,
    separator: Range<usize>,
    stride: Option<i128>,
    padded_width: Option<usize>,
    ambiguous: bool,
}

impl Progression {
    // Each completed field advances the run once. Ranges refer to the same
    // retained token buffer as the index, and are rebuilt on rollover.
    pub(super) fn observe(
        &mut self,
        ids: &[TokenId],
        token: TokenId,
        base: TokenId,
        truncated: bool,
    ) {
        if (base..=base + 9).contains(&token) {
            self.start.get_or_insert(ids.len());
            return;
        }
        let Some(start) = self.start.take() else {
            return;
        };
        let current = Field::parse(&ids[start..], base).filter(|_| start != 0 || !truncated);
        if let (Some(prev), Some(field)) = (self.last, current) {
            let sep = self.end..start;
            let delta = i128::from(field.value) - i128::from(prev.value);
            if sep.len() > MAX_SEPARATOR || ids[sep.clone()] != ids[self.separator.clone()] {
                self.stride = None;
                self.ambiguous = false;
                self.padded_width = None;
            }
            self.ambiguous |= delta == 0 || self.stride.is_some_and(|d| d != delta);
            for observed in [prev, field] {
                if observed.padded {
                    self.padded_width.get_or_insert(observed.width);
                }
            }
            if let Some(minimum) = self.padded_width {
                self.ambiguous |= [prev, field]
                    .iter()
                    .any(|f| f.width < minimum || (f.padded && f.width != minimum));
            }
            self.stride = Some(delta);
            self.separator = sep;
        } else {
            *self = Self::default();
        }
        self.last = current;
        self.end = ids.len();
    }

    pub(super) fn propose(
        &self,
        ids: &[TokenId],
        base: TokenId,
        out: &mut [TokenId],
    ) -> Option<usize> {
        let start = self.start.unwrap_or(ids.len());
        if self.ambiguous
            || self.separator.len() > MAX_SEPARATOR
            || ids[self.end..start] != ids[self.separator.clone()]
        {
            return None;
        }
        let next = i128::from(self.last?.value).checked_add(self.stride?)?;
        let mut value = u64::try_from(next).ok()?;
        let mut digits = [base; DIGITS];
        let mut width = 0;
        loop {
            width += 1;
            digits[DIGITS - width] += TokenId::try_from(value % 10).ok()?;
            value /= 10;
            if value == 0 {
                break;
            }
        }
        width = width.max(self.padded_width.unwrap_or(0));
        let missing = digits[DIGITS - width..].strip_prefix(&ids[start..])?;
        let n = missing.len().min(out.len());
        out[..n].copy_from_slice(&missing[..n]);
        Some(n)
    }
}
