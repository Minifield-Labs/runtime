use crate::session::schema::synthesis::SynthesisPlan;
use minifield_engine_api::{ExecutorError, Result};

#[derive(Clone, Copy, Default)]
pub(super) struct Clock {
    pub received: u64,
    pub source: u64,
    pub emitted: u64,
    pub drained: bool,
}

pub(super) struct Timing {
    pub hop: u64,
    block: u64,
    pitch_right: u64,
    decoder_right: u64,
    pad: bool,
    center: u64,
    half: u32,
}

impl Timing {
    pub fn new(plan: &SynthesisPlan) -> Self {
        let wave = &plan.harmonic;
        let hop = u64::from(wave.frame_hop);
        Self {
            hop,
            block: wave.block_frames.into(),
            pitch_right: wave.pitch_right.into(),
            decoder_right: wave.decoder_right.into(),
            pad: plan.stream.pad_first_nonfinal,
            center: u64::from(plan.stream.notch_center_frames) * hop,
            half: plan.stream.notch_half_samples,
        }
    }

    fn at(&self, received: u64, drained: bool) -> Clock {
        let source = received.saturating_sub(if drained { 0 } else { self.pitch_right });
        let emitted = source.saturating_sub(if drained { 0 } else { self.decoder_right });
        Clock {
            received,
            source,
            emitted,
            drained,
        }
    }

    // Right padding belongs only to the separate empty drain, never the last input block.
    pub fn next(&self, old: Clock, end: u64) -> Clock {
        let rows = self.block.min(end - old.received);
        self.at(old.received + rows, rows == 0)
    }

    pub fn output(&self, old: Clock, end: u64, finish: bool) -> Result<Vec<i16>> {
        let samples = |frames: u64| {
            usize::try_from(frames * self.hop)
                .map_err(|_| ExecutorError::Overflow("waveform sample count"))
        };
        end.checked_mul(self.hop)
            .ok_or(ExecutorError::Overflow("waveform sample clock"))?;
        let real = self.at(end, finish).emitted - old.emitted;
        let pad = if self.pad && !finish && real != 0 && old.emitted == 0 {
            self.pitch_right + self.decoder_right
        } else {
            0
        };
        let mut pcm = Vec::new();
        pcm.try_reserve_exact(samples(real + pad)?)
            .map_err(|_| ExecutorError::ResourceLimit("waveform PCM"))?;
        pcm.resize(samples(pad)?, 0);
        Ok(pcm)
    }

    pub fn append(&self, pcm: &mut Vec<i16>, start: u64, end: u64, speech: &[f32]) -> Result<()> {
        if speech.len() as u64 != (end - start) * self.hop {
            return Err(ExecutorError::BackendFailure("waveform extent"));
        }
        // Positions count real samples only. A transport pad never shifts the notch.
        for (position, &sample) in (start * self.hop..end * self.hop).zip(speech) {
            if !sample.is_finite() {
                return Err(ExecutorError::BackendFailure("nonfinite waveform"));
            }
            let distance = position.abs_diff(self.center);
            let mut value = sample;
            if distance < u64::from(self.half) {
                let distance = u32::try_from(distance)
                    .map_err(|_| ExecutorError::Overflow("waveform notch"))?;
                let ratio = f64::from(distance) / f64::from(self.half);
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "round the raised cosine to the speech format before multiplication"
                )]
                let gain = (0.5 - 0.5 * (std::f64::consts::PI * ratio).cos()) as f32;
                value *= gain;
            }
            #[expect(
                clippy::cast_possible_truncation,
                reason = "clipped PCM explicitly truncates toward zero"
            )]
            let signed = (value.clamp(-1.0, 1.0) * f32::from(i16::MAX)) as i16;
            pcm.push(signed);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{Clock, Result, Timing};

    #[test]
    fn harmonic_stream_delays_pad_and_drain_use_distinct_clocks() -> Result<()> {
        let timing = Timing {
            hop: 2,
            block: 2,
            pitch_right: 1,
            decoder_right: 2,
            pad: true,
            center: 2,
            half: 2,
        };
        let empty = Clock::default();
        let buffered = timing.next(empty, 2);
        assert!(timing.output(empty, 2, false)?.is_empty());
        assert_eq!((buffered.source, buffered.emitted), (1, 0));
        let first = timing.next(buffered, 4);
        assert_eq!((first.source, first.emitted), (3, 1));
        let mut pcm = timing.output(buffered, 4, false)?;
        timing.append(&mut pcm, 0, first.emitted, &[-0.5, 1.0])?;
        assert_eq!(pcm, [0, 0, 0, 0, 0, 0, -16383, 16383]);

        let last = timing.next(first, 5);
        let drained = timing.next(last, 5);
        assert_eq!((last.source, last.emitted), (4, 2));
        assert_eq!((drained.source, drained.emitted), (5, 5));
        let mut tail = timing.output(first, 5, true)?;
        timing.append(&mut tail, first.emitted, last.emitted, &[1.0; 2])?;
        timing.append(&mut tail, last.emitted, drained.emitted, &[1.0; 6])?;
        assert_eq!(tail, [0, 16383, 32767, 32767, 32767, 32767, 32767, 32767]);
        let mut direct = timing.output(empty, 5, true)?;
        timing.append(&mut direct, 0, 5, &[1.0; 10])?;
        assert_eq!(&direct[2..], tail);
        Ok(())
    }
}
