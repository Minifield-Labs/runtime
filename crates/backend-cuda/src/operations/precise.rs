//! Double workspace uses whole CUDA allocations (aligned by `cuMemAlloc`), never
//! byte subviews. Descriptor validation checks contiguous, eight-byte row units.

use crate::{CudaBackend, CudaBuffer, kernels::Kernel, p, product};
use minifield_engine_api::{
    DType, ExecutorError, HarmonicSource, HarmonicSpec, PreciseMode, PreciseTemporal, Result,
};

fn grid(blocks: u64) -> Result<[u32; 3]> {
    if blocks > i32::MAX as u64 {
        return Err(ExecutorError::ResourceLimit(
            "CUDA precise grid exceeds limit",
        ));
    }
    Ok([p(blocks)?, 1, 1])
}

impl CudaBackend {
    pub(super) fn dispatch_precise_temporal(
        &self,
        output: &mut CudaBuffer,
        step: &PreciseTemporal<'_, CudaBuffer>,
    ) -> Result<()> {
        let g = step.validate(output, CudaBuffer::descriptor)?;
        self.writable(output, output.descriptor.layout.dtype())?;
        self.check(step.input, g.input_dtype)?;
        self.check(step.weight, DType::F32)?;
        self.check(step.bias, DType::F32)?;
        Self::distinct(output, &[step.input, step.weight, step.bias])?;
        let rows = p(g.rows)?;
        let channels = p(g.channels)?;
        let outputs = p(g.outputs)?;
        match step.mode {
            PreciseMode::NormalizedElu { gain, window } => {
                self.check(gain, DType::F32)?;
                Self::distinct(output, &[gain])?;
                let mut words = [0; 16];
                words[..6].copy_from_slice(&[
                    rows,
                    channels,
                    outputs,
                    p(g.output_rows)?,
                    p(window.kernel)?,
                    u32::from(g.input_dtype == DType::U8),
                ]);
                // Preserve the full checked logical window, even for short physical rows.
                for (pair, value) in words[6..14].chunks_exact_mut(2).zip([
                    window.stride,
                    window.dilation,
                    window.repeat,
                    window.pad_left,
                ]) {
                    pair[0] = p(value & 0xffff_ffff)?;
                    pair[1] = p(value >> 32)?;
                }
                self.device.launch(
                    Kernel::PreciseNormalizedElu,
                    &[output, step.input, step.weight, step.bias, gain],
                    &words,
                    grid(g.outputs)?,
                    [32, 1, 1],
                    0,
                )
            }
            PreciseMode::Absolute => self.device.launch(
                Kernel::PreciseAbsolute,
                &[output, step.input, step.weight, step.bias],
                &[rows, channels, outputs],
                grid(product(g.rows, g.outputs)?.div_ceil(256))?,
                [256, 1, 1],
                0,
            ),
        }
    }

    pub(super) fn dispatch_harmonic_source(
        &self,
        output: &mut CudaBuffer,
        source: &HarmonicSource<'_, CudaBuffer>,
        spec: HarmonicSpec,
    ) -> Result<()> {
        let g = source.validate(output, spec, CudaBuffer::descriptor)?;
        self.check(source.pitch, DType::F32)?;
        self.check(source.noise, DType::F32)?;
        self.writable(output, DType::F32)?;
        self.writable(source.next, DType::U8)?;
        Self::distinct(output, &[source.pitch, source.noise, source.next])?;
        Self::distinct(source.next, &[source.pitch, source.noise])?;
        if let Some(prior) = source.prior {
            self.check(prior, DType::U8)?;
            Self::distinct(output, &[prior])?;
            Self::distinct(source.next, &[prior])?;
        }
        // On reset the prior binding is unused. No zero buffer or read is needed.
        let prior = source.prior.unwrap_or(source.next);
        self.device.launch(
            Kernel::HarmonicSource,
            &[output, source.next, source.pitch, source.noise, prior],
            &[
                p(g.frames)?,
                p(g.partials)?,
                p(g.noise_rows)?,
                u32::from(source.prior.is_some()),
                p(g.sample_offset & 0xffff_ffff)?,
                p(g.sample_offset >> 32)?,
                spec.sample_rate,
                spec.hop,
                spec.voiced_threshold.to_bits(),
                spec.amplitude.to_bits(),
                spec.voiced_noise.to_bits(),
                spec.unvoiced_divisor.to_bits(),
            ],
            grid(g.partials)?,
            [32, 1, 1],
            0,
        )
    }
}
