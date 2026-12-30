//! One positioned block is indivisible, even when its pooled rows take many
//! root steps. A reset can replace a full history while the old one is live.

use minifield_engine_api::{
    BackendCapabilities, BackendKind, DType, ExecutorError, GqaSpec, InferenceOps, OperationKind,
    Result,
};

use super::{AudioConfig, StreamedConfig};
use crate::{
    audio::TILE_ROWS,
    sequence::{executor::LAYERS_PER_STEP, stage::placement::StreamedCache},
};

#[derive(Default)]
pub(in crate::session) struct StreamedDemand {
    pub history_bytes: u64,
    pub cache: StreamedCache,
    pub scratch_bytes: u64,
    pub host_bytes: u64,
    pub largest_allocation_bytes: u64,
    largest_elements: u64,
    device: bool,
}

fn product(a: u64, b: u64) -> Result<u64> {
    a.checked_mul(b)
        .ok_or(ExecutorError::Overflow("streamed extent"))
}

fn add(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b)
        .ok_or(ExecutorError::Overflow("streamed byte sum"))
}

impl StreamedDemand {
    pub(in crate::session) fn validate_device(&self, caps: BackendCapabilities) -> Result<()> {
        caps.validate(
            DType::F32,
            OperationKind::CrossAttention,
            2,
            self.largest_elements,
            self.largest_allocation_bytes,
        )
    }

    fn slot(&mut self, rows: u64, width: u64) -> Result<u64> {
        let count = product(rows, width)?;
        u32::try_from(count).map_err(|_| ExecutorError::Overflow("streamed kernel index"))?;
        let mut bytes = 4 * count;
        if self.device && count != 0 {
            bytes = bytes.max(256).next_power_of_two();
        }
        isize::try_from(bytes).map_err(|_| ExecutorError::Overflow("streamed buffer size"))?;
        self.largest_elements = self.largest_elements.max(count);
        self.largest_allocation_bytes = self.largest_allocation_bytes.max(bytes);
        Ok(bytes)
    }

    // Preserve both the device high water and the simultaneous aggregate.
    fn include(&mut self, scratch: u64, host: u64) -> Result<()> {
        let peak = add(self.scratch_bytes, self.host_bytes)?.max(add(scratch, host)?);
        self.scratch_bytes = self.scratch_bytes.max(scratch);
        self.host_bytes = peak - self.scratch_bytes;
        Ok(())
    }

    fn stem(
        &mut self,
        cfg: &StreamedConfig,
        bins: u32,
        positioned: u64,
        max_elements: u64,
    ) -> Result<()> {
        let mut rows = u64::from(cfg.max_positions);
        let mut work = 0;
        for (index, stage) in cfg.temporal_stem.iter().enumerate().rev() {
            let input = if index == 0 {
                bins
            } else {
                cfg.temporal_stem[index - 1].output_size
            };
            let output = u64::from(stage.output_size);
            let kernel = u64::from(stage.kernel_size);
            let columns = kernel * u64::from(input);
            let tile = TILE_ROWS.min(max_elements / columns);
            if tile == 0 {
                return Err(ExecutorError::ResourceLimit("temporal window extent"));
            }
            // All stages share one fence. A tiled output keeps its destination,
            // a reusable full tile and at most one distinct short tail.
            let mut buffers =
                |n| -> Result<u64> { Ok(self.slot(n, columns)? + 2 * self.slot(n, output)?) };
            work = add(work, buffers(rows.min(tile))?)?;
            if rows > tile {
                work = add(work, buffers((rows - tile).min(tile - 1))?)?;
                work = add(work, self.slot(rows, output)?)?;
            }
            // Invert 1 + floor((input + 2*padding - kernel) / stride),
            // including the last input that still produces this many rows.
            rows = add(product(rows, stage.stride.into())?, kernel - 1)?
                .checked_sub(2 * u64::from(stage.padding))
                .filter(|&n| n > 0)
                .ok_or(ExecutorError::InvalidShape("no bounded temporal input"))?;
        }
        let upload = self.slot(rows, bins.into())?;
        let raw = product(rows, 4 * u64::from(bins))?;
        // Flattening can temporarily keep the original rows and their headers.
        let headers = product(rows, size_of::<Vec<f32>>() as u64)?;
        self.include(0, add(2 * raw, headers)?)?;
        self.include(upload, raw * (1 + u64::from(self.device)))?;
        // Cropped rows, copied positions and their sum coexist with the input.
        self.include(add(work, upload + 3 * positioned)?, raw)
    }
}

impl AudioConfig {
    pub(in crate::session) fn streamed_demand(
        &self,
        backend: &impl InferenceOps,
    ) -> Result<StreamedDemand> {
        let cfg = self
            .streamed
            .as_ref()
            .ok_or(ExecutorError::MissingRequiredTensor)?;
        let sequence = self
            .sequence
            .as_ref()
            .ok_or(ExecutorError::MissingRequiredTensor)?
            .config();
        let caps = backend.capabilities();
        let mut demand = StreamedDemand {
            device: backend.identity().kind != BackendKind::Cpu,
            ..StreamedDemand::default()
        };
        let limit = caps
            .max_elements
            .min(caps.max_allocation_bytes / 4)
            .min(isize::MAX as u64 / 4);
        let rows = u64::from(cfg.max_positions);
        let depth = sequence.layers.len() as u64;
        let spec = GqaSpec::new(
            sequence.attention_heads,
            sequence.key_value_heads,
            sequence.head_dim,
        )?;
        let kv = spec.key_value_heads().packed_width()?;
        let width = u64::from(sequence.hidden_size);
        let hidden = demand.slot(rows, width)?;
        demand.stem(cfg, self.mel_bins, hidden, limit)?;
        let transfer = product(rows, 4 * width)? * (1 + u64::from(demand.device));
        let query = demand.slot(rows, spec.query_heads().packed_width()?)?;
        let keys = demand.slot(rows, kv)?;
        let inner = demand.slot(rows, sequence.effective_intermediate_size.into())?;
        demand.cache = StreamedCache {
            capacity: rows,
            row_bytes: product(depth, product(8, kv)?)?,
        };
        demand.history_bytes = product(rows, demand.cache.row_bytes)?;

        // One upload and four residual/norm/bias slots. Q and FFN each reuse
        // their pre-bias slot; K/V need a third for biased V. With a prefix,
        // two additional slots gather old and fresh K/V in chronological order.
        let slots = 5 * hidden + 2 * query + 3 * keys + 2 * inner;
        let gather = if rows >= 2 * u64::from(cfg.mean_pool) {
            2 * keys
        } else {
            0
        };
        let temporary = demand.slot(1, backend.cross_gqa_workspace(rows, rows, spec)?)?;
        if demand.device {
            let queued = product(depth.min(LAYERS_PER_STEP as u64), temporary)?;
            demand.include(add(slots + gather, queued)?, 0)?;
        } else {
            demand.include(slots + gather, temporary)?;
        }
        // Recorder slots persist through hidden readback, backend temporaries
        // only through their own slice's fence. Media readbacks release tiles.
        demand.include(slots + gather, transfer)?;
        let projected = demand.slot(rows, cfg.projector_hidden.into())?;
        let output = demand.slot(rows, cfg.projector_output.into())?;
        let groups = rows / u64::from(cfg.mean_pool);
        let pooled = demand.slot(groups, cfg.projector_output.into())?;
        demand.include(
            hidden + 3 * projected + 2 * output + pooled,
            4 * rows * width,
        )?;
        let result = product(groups, 4 * u64::from(cfg.projector_output))?;
        demand.include(pooled, result * (1 + u64::from(demand.device)))?;
        // The pooled vector remains owned through every root quantum.
        demand.host_bytes = demand.host_bytes.max(result);
        Ok(demand)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::fixtures;

    #[test]
    fn streamed_demand_reserves_a_full_private_reset_and_checks_raw_extent() -> Result<()> {
        let mut audio = fixtures::Fixture::text()
            .streamed()
            .plan(fixtures::options().loader)?
            .audio
            .ok_or(ExecutorError::MissingRequiredTensor)?;
        let backend = fixtures::backend();
        let device = backend.borrow();
        let demand = audio.streamed_demand(&*device)?;
        let history = 160 * 4 * 2 * 4;
        assert_eq!(demand.history_bytes, history);
        assert_eq!(demand.cache.row_bytes, 4 * 2 * 4);
        let mut caps = device.capabilities();
        caps.max_allocation_bytes = demand.largest_allocation_bytes - 1;
        assert!(matches!(
            demand.validate_device(caps),
            Err(ExecutorError::ResourceLimit(_))
        ));
        let cfg = audio
            .streamed
            .as_mut()
            .ok_or(ExecutorError::MissingRequiredTensor)?;
        cfg.temporal_stem[0].stride = u32::MAX;
        assert!(matches!(
            audio.streamed_demand(&*device),
            Err(ExecutorError::Overflow(_))
        ));
        Ok(())
    }
}
