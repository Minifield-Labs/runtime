//! Route a single decoded window to its owners. Split Q8 outputs keep the
//! scales until every codes submission completes, then send the scales alone.

use minifield_engine_api::{ExecutorError, RangedWeightOps, Result, WeightChunk};
use sha2::Digest;

use super::super::{paired::PairedPublication, transfer::Writers};
use super::{
    BLOCK, BLOCK_BYTES, Destination, Encoding, GROUP, GROUP_BYTES, GgufOptions, Origin, OwnedIndex,
    SourceBytes, TypedWeights, Upload, WeightPlan, decode_range, hash_step, repack,
};

// An indivisible scalar, Q8 block or row-local repack group. All widths are
// bytes, including the promoted F32 transfer (not the logical F16 scale width).
#[derive(Clone, Copy)]
struct Quantum {
    raw: usize,
    output: u64,
    scales: u64,
}

impl Quantum {
    fn new(encoding: Encoding, packed: bool) -> Self {
        let (raw, output, scales) = match encoding {
            Encoding::F16 | Encoding::BF16 => (2, 4, 0),
            Encoding::F32 => (4, 4, 0),
            Encoding::Q8 if packed => (GROUP_BYTES, GROUP as u64, 4),
            Encoding::Q8 => (BLOCK_BYTES, BLOCK as u64 * 4, 0),
        };
        Self {
            raw,
            output,
            scales,
        }
    }

    fn capacity(self, window: u64, budget: u64, copies: u64) -> Result<usize> {
        // Source windows borrow the already charged input. During repack both
        // decoded streams coexist with a private copy of the larger per lane.
        let largest = self.output.max(self.scales);
        let retained = self.output + self.scales + copies * largest;
        let units = (window / largest.max(self.raw as u64)).min(budget / retained);
        if units == 0 {
            return Err(ExecutorError::ResourceLimit(
                "cannot stage one GGUF weight unit",
            ));
        }
        Ok(usize::try_from(units).unwrap_or(usize::MAX))
    }
}

fn byte_offset(units: usize, width: u64) -> Result<u64> {
    (units as u64)
        .checked_mul(width)
        .ok_or(ExecutorError::Overflow("GGUF output byte offset"))
}

fn validate_extent(target: &Destination, units: usize, width: u64) -> Result<()> {
    let bytes = target
        .operator
        .element_count()?
        .checked_mul(target.upload.byte_width())
        .ok_or(ExecutorError::Overflow("GGUF output byte count"))?;
    if bytes != byte_offset(units, width)? {
        return Err(ExecutorError::InvalidShape("GGUF output extent mismatch"));
    }
    Ok(())
}

fn finish<B: RangedWeightOps>(
    writers: &mut Writers<B, 2>,
    backends: [&B; 2],
    publication: &mut PairedPublication<B>,
    target: &mut Destination,
) -> Result<()> {
    writers.finish(
        backends,
        &mut publication.stages,
        &mut target.name,
        target.storage,
        target.source,
    )
}

fn raw_tensor<'a>(upload: &Upload, source: &'a SourceBytes) -> Result<&'a [u8]> {
    let (primary, companion) = source.parts();
    upload.tensor.bytes(match upload.tensor.origin {
        Origin::Primary => primary,
        Origin::Companion => companion.ok_or(ExecutorError::MissingRequiredTensor)?,
    })
}

struct Payload<B: RangedWeightOps> {
    bytes: SourceBytes,
    budget: u64,
    uploads: std::vec::IntoIter<Upload>,
    read: usize,
    output: Writers<B, 2>,
    scales: Writers<B, 2>,
    pending_scales: Option<(u64, Vec<f32>)>,
}

impl<B: RangedWeightOps> Payload<B> {
    fn step(
        &mut self,
        backends: [&B; 2],
        publication: &mut PairedPublication<B>,
        window: u64,
    ) -> Result<()> {
        let upload = self
            .uploads
            .as_mut_slice()
            .first_mut()
            .ok_or(ExecutorError::CompletionConsumed)?;
        let target = &mut upload.target;
        if self.output.pending() || self.scales.pending() {
            if self.output.poll()?
                && self.scales.poll()?
                && self.pending_scales.is_none()
                && self.read == upload.tensor.len
            {
                finish(&mut self.output, backends, publication, target)?;
                if let Some(scales) = &mut upload.scales {
                    finish(&mut self.scales, backends, publication, scales)?;
                }
                self.uploads.next();
                self.read = 0;
            }
            return Ok(());
        }
        if let Some((offset, scales)) = self.pending_scales.take() {
            return self
                .scales
                .append(backends, offset, WeightChunk::F32(&scales));
        }

        let slots = publication.route(target.index)?;
        if self.read == 0 {
            self.output
                .begin(backends, slots, target.operator, target.storage)?;
            if let Some(scales) = &upload.scales {
                self.scales.begin(
                    backends,
                    publication.route(scales.index)?,
                    scales.operator,
                    scales.storage,
                )?;
            }
        }
        let quantum = Quantum::new(upload.tensor.encoding, upload.scales.is_some());
        let capacity =
            quantum.capacity(window, self.budget, slots.iter().flatten().count() as u64)?;
        let raw = raw_tensor(upload, &self.bytes)?;
        let start = self.read / quantum.raw;
        let count = capacity.min((raw.len() - self.read) / quantum.raw);
        // The remaining slice bounds both the multiplication and the sum.
        let end = self.read + count * quantum.raw;
        let offset = byte_offset(start, quantum.output)?;
        let chunk = &raw[self.read..end];
        if upload.scales.is_some() {
            let (codes, scales) = repack(chunk)?;
            self.pending_scales = Some((byte_offset(start, quantum.scales)?, scales));
            self.output
                .append(backends, offset, WeightChunk::U8(&codes))?;
        } else {
            let elements = usize::try_from(byte_offset(count, quantum.output)? / 4)
                .map_err(|_| ExecutorError::Overflow("GGUF decoded window"))?;
            let values = decode_range(upload.tensor.encoding, chunk, elements)?;
            self.output
                .append(backends, offset, WeightChunk::F32(&values))?;
        }
        self.read = end;
        Ok(())
    }
}

type Pair<Buffer> = [TypedWeights<Buffer>; 2];

pub(crate) struct PairedGguf<B: RangedWeightOps> {
    input: Option<OwnedIndex>,
    options: GgufOptions,
    window: u64,
    config_hash: [u8; 32],
    asset_hash: Option<[u8; 32]>,
    payload: Option<Payload<B>>,
    publication: PairedPublication<B>,
}

impl<B: RangedWeightOps> PairedGguf<B> {
    pub(crate) fn new(input: OwnedIndex, options: GgufOptions, window: u64) -> Result<Self> {
        if window == 0 {
            return Err(ExecutorError::InvalidArgument("empty GGUF upload window"));
        }
        Ok(Self {
            config_hash: input.config_hash,
            input: Some(input),
            options,
            window,
            asset_hash: None,
            payload: None,
            publication: PairedPublication::new(),
        })
    }

    pub(crate) fn bind(&mut self, backends: [&B; 2]) -> Result<()> {
        self.publication.bind(backends)
    }

    pub(crate) fn poll_hash(&mut self) -> Result<bool> {
        let input = self
            .input
            .as_mut()
            .ok_or(ExecutorError::CompletionConsumed)?;
        if self.asset_hash.is_none()
            && hash_step(&input.bytes, &mut input.digest, &mut input.hashed)
        {
            self.asset_hash = Some(core::mem::take(&mut input.digest).finalize().into());
        }
        Ok(self.asset_hash.is_some())
    }

    pub(crate) fn prepare(&mut self, merged: WeightPlan, stages: [&WeightPlan; 2]) -> Result<()> {
        let input = self.input.take().ok_or(ExecutorError::CompletionConsumed)?;
        let uploads =
            input
                .index
                .prepare_paired(merged, self.options, &mut self.publication, stages)?;
        // Preflight all streams before the first backend allocation, including
        // late companion slices or a tied table requiring two transfer copies.
        for upload in &uploads {
            let slots = self.publication.route(upload.target.index)?;
            let quantum = Quantum::new(upload.tensor.encoding, upload.scales.is_some());
            quantum.capacity(
                self.window,
                input.budget,
                slots.iter().flatten().count() as u64,
            )?;
            let len = raw_tensor(upload, &input.bytes)?.len();
            if !len.is_multiple_of(quantum.raw) {
                return Err(ExecutorError::InvalidShape("incomplete GGUF weight unit"));
            }
            let units = len / quantum.raw;
            validate_extent(&upload.target, units, quantum.output)?;
            if let Some(scales) = &upload.scales {
                let routes = self.publication.route(scales.index)?;
                if routes.map(|slot| slot.is_some()) != slots.map(|slot| slot.is_some()) {
                    return Err(ExecutorError::InvalidTie);
                }
                validate_extent(scales, units, quantum.scales)?;
            }
        }
        self.payload = Some(Payload {
            bytes: input.bytes,
            budget: input.budget,
            uploads: uploads.into_iter(),
            read: 0,
            output: Writers::new(),
            scales: Writers::new(),
            pending_scales: None,
        });
        Ok(())
    }

    pub(crate) fn poll_weights(
        &mut self,
        backends: &mut [&mut B; 2],
    ) -> Result<Option<Pair<B::Buffer>>> {
        let hash = self.asset_hash.ok_or(ExecutorError::CompletionConsumed)?;
        if let Some(payload) = &mut self.payload {
            payload.step(
                backends.each_ref().map(|backend| &**backend),
                &mut self.publication,
                self.window,
            )?;
            if payload.uploads.len() == 0 {
                self.payload = None;
            }
            return Ok(None);
        }
        self.publication
            .poll_finish(backends, self.config_hash, hash)
    }
}

#[cfg(test)]
mod tests {
    use super::{Encoding, ExecutorError, Quantum, Result};

    #[test]
    fn ranged_weight_gguf_window_minima() -> Result<()> {
        for (encoding, packed, window, minima) in [
            (Encoding::F32, false, 4, [8, 12]),
            (Encoding::F16, false, 4, [8, 12]),
            (Encoding::BF16, false, 4, [8, 12]),
            (Encoding::Q8, false, 128, [256, 384]),
            (Encoding::Q8, true, 136, [260, 388]),
        ] {
            let unit = Quantum::new(encoding, packed);
            for (copies, minimum) in [1, 2].into_iter().zip(minima) {
                assert!(matches!(
                    unit.capacity(window, minimum - 1, copies),
                    Err(ExecutorError::ResourceLimit(_))
                ));
                assert!(matches!(
                    unit.capacity(window - 1, minimum, copies),
                    Err(ExecutorError::ResourceLimit(_))
                ));
                assert_eq!(unit.capacity(window, minimum, copies)?, 1);
                assert_eq!(unit.capacity(3 * window - 1, 3 * minimum, copies)?, 2);
                assert_eq!(unit.capacity(3 * window, 3 * minimum - 1, copies)?, 2);
            }
        }
        Ok(())
    }
}
