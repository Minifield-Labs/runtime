use minifield_engine_api::{ExecutorError, Result};

pub(super) fn wav_sizes(samples: usize) -> Result<(u32, u32, usize)> {
    let data = u32::try_from(samples)
        .ok()
        .and_then(|count| count.checked_mul(2))
        .ok_or(ExecutorError::Overflow("PCM data exceeds WAV chunk size"))?;
    let riff = data.checked_add(36).ok_or(ExecutorError::Overflow(
        "WAV header and samples exceed RIFF chunk size",
    ))?;
    let bytes = usize::try_from(u64::from(riff) + 8)
        .map_err(|_| ExecutorError::Overflow("WAV exceeds host address space"))?;
    Ok((data, riff, bytes))
}

/// Wrap signed mono PCM samples in a little-endian, 16-bit RIFF/WAVE stream.
pub fn write_wav_i16(pcm: &[i16], sample_rate: u32) -> Result<Vec<u8>> {
    if sample_rate == 0 {
        return Err(ExecutorError::InvalidArgument(
            "WAV sample rate must be positive",
        ));
    }
    let byte_rate = sample_rate
        .checked_mul(2)
        .ok_or(ExecutorError::Overflow("WAV byte rate exceeds u32"))?;
    let (data, riff, bytes) = wav_sizes(pcm.len())?;
    let mut out = Vec::new();
    out.try_reserve_exact(bytes)
        .map_err(|_| ExecutorError::ResourceLimit("WAV allocation failed"))?;
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff.to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16_u32.to_le_bytes()); // PCM format chunk length
    out.extend_from_slice(&1_u16.to_le_bytes()); // linear PCM
    out.extend_from_slice(&1_u16.to_le_bytes()); // one channel
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&2_u16.to_le_bytes()); // block alignment
    out.extend_from_slice(&16_u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data.to_le_bytes());
    for sample in pcm {
        out.extend_from_slice(&sample.to_le_bytes());
    }
    Ok(out)
}
