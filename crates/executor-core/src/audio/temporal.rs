//! Bounded time-major windows, output-space halo removal and absolute position addition.

use super::{AudioEncoder, AudioTask, Phase, elements, flatten};
use crate::{
    SequencePrefix,
    session::{
        media::{MediaTask, MediaWeights},
        schema::StreamedConfig,
    },
};
use minifield_engine_api::{
    AllocationClass, EncoderOps, ExecutorError, RectCopy2d, Result, Shape, TemporalWindowSpec,
};
use std::rc::Rc;

pub(crate) const TILE_ROWS: u64 = 64;
const POSITIONS: &str = "audio.position.weight";

struct Stage {
    spec: TemporalWindowSpec,
    columns: u64,
    output: u64,
    tile_rows: u64,
    max_rows: u64,
    weight: String,
    bias: String,
}

pub(super) struct TemporalStem {
    stages: Vec<Stage>,
    input: u64,
    hidden: u64,
    positions: u64,
    max_elements: u64,
}

impl TemporalStem {
    pub(super) fn new<B: EncoderOps>(
        weights: &MediaWeights<B>,
        input_bins: u32,
        config: StreamedConfig,
        placed: bool,
    ) -> Result<Self> {
        let caps = weights.capabilities()?;
        let max_elements = caps
            .max_elements
            .min(caps.max_allocation_bytes / 4)
            .min(isize::MAX as u64 / 4);
        let mut stages = Vec::with_capacity(config.temporal_stem.len());
        let input = u64::from(input_bins);
        let mut hidden = input;
        for (index, layer) in config.temporal_stem.into_iter().enumerate() {
            let spec = TemporalWindowSpec {
                kernel: layer.kernel_size.into(),
                stride: layer.stride.into(),
                dilation: 1,
                repeat: 1,
                pad_left: layer.padding.into(),
                pad_right: layer.padding.into(),
            };
            let columns = spec.output_columns(hidden)?;
            let output = u64::from(layer.output_size);
            let weight = format!("audio.temporal_stem.{index}.weight");
            let bias = format!("audio.temporal_stem.{index}.bias");
            if weights.matrix_shape(&weight)? != [output, columns] {
                return Err(ExecutorError::InvalidShape("temporal stage width mismatch"));
            }
            let tile_rows = TILE_ROWS.min(max_elements / columns);
            if tile_rows == 0 {
                return Err(ExecutorError::ResourceLimit("temporal window extent"));
            }
            stages.push(Stage {
                spec,
                columns,
                output,
                tile_rows,
                max_rows: max_elements / output,
                weight,
                bias,
            });
            hidden = output;
        }
        let positions = u64::from(config.max_positions);
        // Paired admission sizes every stage before cropping. A large trim
        // can't be used to exceed the admitted input and tile storage.
        if placed && let Some(last) = stages.last_mut() {
            last.max_rows = last.max_rows.min(positions);
        }
        if weights.matrix_shape(POSITIONS)? != [positions, hidden] {
            return Err(ExecutorError::InvalidShape("audio position table shape"));
        }
        Ok(Self {
            stages,
            input,
            hidden,
            positions,
            max_elements,
        })
    }

    fn output_rows(&self, mut rows: u64) -> Result<u64> {
        if rows > self.max_elements / self.input {
            return Err(ExecutorError::ResourceLimit("audio input extent"));
        }
        for stage in &self.stages {
            rows = stage.spec.output_rows(rows)?;
            if rows > stage.max_rows {
                return Err(ExecutorError::ResourceLimit("temporal activation extent"));
            }
        }
        Ok(rows)
    }
}

impl<B: EncoderOps> AudioEncoder<B> {
    pub(crate) fn is_streamed(&self) -> bool {
        self.temporal.is_some()
    }

    fn geometry(
        &self,
        raw_frames: u64,
        trim_left: u64,
        trim_right: u64,
        position: u64,
    ) -> Result<(&Rc<TemporalStem>, u64, u64)> {
        let stem = self
            .temporal
            .as_ref()
            .ok_or(ExecutorError::InvalidArgument(
                "audio encoder does not accept feature blocks",
            ))?;
        let sequence = self
            .sequence
            .as_ref()
            .ok_or(ExecutorError::MissingRequiredTensor)?;
        let raw = stem.output_rows(raw_frames)?;
        let rows = raw
            .checked_sub(trim_left)
            .and_then(|n| n.checked_sub(trim_right))
            .filter(|&n| n != 0)
            .ok_or(ExecutorError::InvalidShape("empty cropped audio block"))?;
        let end = position
            .checked_add(rows)
            .ok_or(ExecutorError::Overflow("audio block position"))?;
        if end > stem.positions.min(sequence.limits().max_logical_tokens) {
            return Err(ExecutorError::OutOfBounds("audio block exceeds context"));
        }
        let pooled = self
            .projector
            .ok_or(ExecutorError::MissingRequiredTensor)?
            .block_rows(rows, stem.max_elements)?;
        Ok((stem, end, pooled))
    }

    pub(crate) fn block_extent(
        &self,
        raw_frames: u64,
        trim_left: u64,
        trim_right: u64,
        position: u64,
    ) -> Result<(u64, u64)> {
        let (_, end, pooled) = self.geometry(raw_frames, trim_left, trim_right, position)?;
        Ok((end, pooled))
    }

    pub(crate) fn block_rows(
        &self,
        raw_frames: u64,
        trim_left: u64,
        trim_right: u64,
        position: u64,
    ) -> Result<u64> {
        let (_, pooled) = self.block_extent(raw_frames, trim_left, trim_right, position)?;
        Ok(pooled)
    }

    pub(crate) fn begin_block(
        &self,
        source: Option<&SequencePrefix<B>>,
        frames: Vec<Vec<f32>>,
        trim_left: u64,
        trim_right: u64,
        position: u64,
    ) -> Result<AudioTask<B>> {
        self.validate_frames(&frames)?;
        let raw_frames = frames.len() as u64;
        let (stem, end, pooled) = self.geometry(raw_frames, trim_left, trim_right, position)?;
        let rows = end - position;
        if position != source.map_or(0, SequencePrefix::logical_length) {
            return Err(ExecutorError::InvalidArgument("stale audio block position"));
        }
        self.weights.validate_live()?;
        let sequence = self
            .sequence
            .as_ref()
            .ok_or(ExecutorError::MissingRequiredTensor)?;
        sequence.validate_live()?;
        let prefix = source.map(|p| sequence.snapshot_state(p)).transpose()?;
        Ok(AudioTask {
            weights: Rc::clone(&self.weights),
            sequence: Some(sequence.fork_view()),
            projector: self.projector,
            complete: false,
            count: u32::try_from(rows).map_err(|_| ExecutorError::Overflow("audio block rows"))?,
            stable_rows: usize::try_from(pooled)
                .map_err(|_| ExecutorError::Overflow("pooled audio rows"))?,
            pre_edge: None,
            prefix,
            phase: Phase::BlockInput(Block {
                stem: Rc::clone(stem),
                frames: flatten(frames, self.mel_bins)?,
                raw_frames,
                trim_left,
                position,
                rows,
            }),
        })
    }
}

pub(super) struct Block {
    stem: Rc<TemporalStem>,
    frames: Vec<f32>,
    raw_frames: u64,
    trim_left: u64,
    position: u64,
    rows: u64,
}

impl Block {
    pub(super) fn record<B: EncoderOps>(
        &self,
        weights: &Rc<MediaWeights<B>>,
    ) -> Result<MediaTask<B>> {
        let shape = Shape::new(&[self.rows, self.stem.hidden])?;
        weights.record(elements(shape)?, |backend, scratch| {
            let mut rows = self.raw_frames;
            let input = Shape::new(&[rows, self.stem.input])?;
            scratch.push(backend.upload_f32(input, &self.frames)?);
            let mut source = 0;
            for stage in &self.stem.stages {
                rows = stage.spec.output_rows(rows)?;
                source = stage.record(backend, weights, scratch, source, rows)?;
            }
            let region = |start| RectCopy2d::new(start, 0, 0, 0, self.rows, self.stem.hidden);
            if rows != self.rows {
                let mut cropped = backend.allocate_f32_uninit(shape, AllocationClass::Scratch)?;
                let result =
                    backend.copy_rect_2d(&mut cropped, &scratch[source], region(self.trim_left));
                source = scratch.len();
                scratch.push(weights.written(cropped, result)?);
            }
            let mut positions = backend.allocate_f32_uninit(shape, AllocationClass::Scratch)?;
            let result = backend.copy_rect_2d(
                &mut positions,
                weights.dense(POSITIONS)?,
                region(self.position),
            );
            let table = scratch.len();
            scratch.push(weights.written(positions, result)?);
            let mut output = backend.allocate_f32_uninit(shape, AllocationClass::Scratch)?;
            let result = backend.add(&mut output, &scratch[source], &scratch[table]);
            weights.written(output, result)
        })
    }
}

impl Stage {
    fn record<B: EncoderOps>(
        &self,
        backend: &mut B,
        weights: &MediaWeights<B>,
        scratch: &mut Vec<B::Buffer>,
        source: usize,
        rows: u64,
    ) -> Result<usize> {
        let weight = weights.dense(&self.weight)?;
        let bias = weights.dense(&self.bias)?;
        let destination = scratch.len();
        if rows > self.tile_rows {
            let shape = Shape::new(&[rows, self.output])?;
            scratch.push(backend.allocate_f32_uninit(shape, AllocationClass::Scratch)?);
        }
        // Reuse the full tile in stream order. Only the shorter tail needs new storage.
        // Register every destination before dispatch so partial writes retire at the fence.
        let mut first = 0;
        while first < rows {
            let count = self.tile_rows.min(rows - first);
            let start = scratch.len();
            for width in [self.columns, self.output, self.output] {
                let shape = Shape::new(&[count, width])?;
                scratch.push(backend.allocate_f32_uninit(shape, AllocationClass::Scratch)?);
            }
            let (buffers, tile) = scratch.split_at_mut(start);
            let [windows, projected, biased] = &mut tile.as_chunks_mut::<3>().0[0];
            while rows - first >= count {
                backend.temporal_windows(windows, &buffers[source], self.spec, first)?;
                backend.linear(projected, windows, weight)?;
                backend.add_bias(biased, projected, bias)?;
                backend.gelu(projected, biased)?;
                if count == rows {
                    return Ok(start + 1);
                }
                backend.copy_rect_2d(
                    &mut buffers[destination],
                    projected,
                    RectCopy2d::new(0, 0, first, 0, count, self.output),
                )?;
                first += count;
            }
        }
        Ok(destination)
    }
}
