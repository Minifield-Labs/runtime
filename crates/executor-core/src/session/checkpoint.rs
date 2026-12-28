//! Host-only checkpoint data. A change to one field shares all the others.
use crate::PointerOutput;
use std::{ops::Deref, sync::Arc};

#[derive(Clone, Default)]
pub(crate) struct HiddenRow {
    values: Arc<Vec<f32>>,
    start: usize,
}

impl HiddenRow {
    pub(crate) fn last(values: Vec<f32>, width: usize) -> Self {
        let start = values.len().saturating_sub(width);
        Self {
            values: Arc::new(values),
            start,
        }
    }
}

impl Deref for HiddenRow {
    type Target = [f32];

    fn deref(&self) -> &[f32] {
        &self.values[self.start..]
    }
}

#[derive(Clone, Default)]
pub(super) struct FrozenStatePayload {
    pub hidden: HiddenRow,
    pub scores: Arc<Vec<f32>>,
    pub pointer: Option<Arc<PointerOutput>>,
    pub history: Arc<Vec<Vec<u32>>>,
    pub queue: Arc<Vec<Vec<u32>>>,
    // Complete source features persist until the first prompt commits its K/V memory.
    pub source_rows: Option<Arc<Vec<f32>>>,
    pub mel_frames: Option<Arc<Vec<Vec<f32>>>>,
}
