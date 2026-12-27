//! Streaming inverse STFT. Only the overlap and stream cursor belong to a session;
//! the decoder owns the transform tables and reusable work arrays.

use std::{f64::consts::TAU, sync::Arc};

use minifield_engine_api::{ExecutorError, Result};

use crate::session::schema::Spectrum;

#[derive(Clone, Copy, Default)]
struct Complex {
    re: f64,
    im: f64,
}

impl Complex {
    fn rotate(self, root: Self) -> Self {
        Self {
            re: root.re * self.re - root.im * self.im,
            im: root.re * self.im + root.im * self.re,
        }
    }
}

fn radix_two(values: &mut [Complex], roots: &[Complex]) {
    let shift = usize::BITS - values.len().trailing_zeros();
    for i in 0..values.len() {
        let reverse = i.reverse_bits() >> shift;
        if i < reverse {
            values.swap(i, reverse);
        }
    }
    let mut span = 2;
    while span <= values.len() {
        let step = roots.len() / span;
        for group in values.chunks_exact_mut(span) {
            let (lo, hi) = group.split_at_mut(span / 2);
            for (j, (a, b)) in lo.iter_mut().zip(hi).enumerate() {
                let rotated = b.rotate(roots[j * step]);
                b.re = a.re - rotated.re;
                b.im = a.im - rotated.im;
                a.re += rotated.re;
                a.im += rotated.im;
            }
        }
        span *= 2;
    }
}

// Peel off odd factors first so each power-of-two leaf uses in-place butterflies.
// A remaining prime gives width 1: the combination below is its direct inverse DFT.
fn inverse_unscaled(values: &mut [Complex], scratch: &mut [Complex], roots: &[Complex]) {
    let n = values.len();
    if n.is_power_of_two() {
        radix_two(values, roots);
        return;
    }
    let odd = n >> n.trailing_zeros();
    let mut radix = 3;
    while radix <= odd / radix && !odd.is_multiple_of(radix) {
        radix += 2;
    }
    if radix > odd / radix {
        radix = odd;
    }
    let width = n / radix;
    if width == 1 {
        scratch.copy_from_slice(values);
    } else {
        for (r, group) in scratch.chunks_exact_mut(width).enumerate() {
            for (j, value) in group.iter_mut().enumerate() {
                *value = values[j * radix + r];
            }
        }
        for (group, work) in scratch
            .chunks_exact_mut(width)
            .zip(values.chunks_exact_mut(width))
        {
            inverse_unscaled(group, work, roots);
        }
    }

    let stride = roots.len() / n;
    for (k, value) in values.iter_mut().enumerate() {
        let column = k % width;
        let mut sum = scratch[column];
        let step = k * stride;
        let mut angle = 0;
        for r in 1..radix {
            angle += step;
            if angle >= roots.len() {
                angle -= roots.len();
            }
            let term = scratch[r * width + column].rotate(roots[angle]);
            sum.re += term.re;
            sum.im += term.im;
        }
        *value = sum;
    }
}

#[derive(Clone, Copy, Default)]
struct Overlap {
    weighted: f32,
    weight: f32,
}

impl Overlap {
    fn normalized(self) -> f32 {
        if self.weight > 1e-8 {
            self.weighted / self.weight
        } else {
            self.weighted
        }
    }
}

pub(super) struct Samples {
    pub(super) pcm: Vec<i16>,
    #[cfg(test)]
    pub(super) floats: Vec<f32>,
}

impl Samples {
    pub(super) fn new(capacity: usize) -> Self {
        Self {
            pcm: Vec::with_capacity(capacity),
            #[cfg(test)]
            floats: Vec::with_capacity(capacity),
        }
    }

    #[allow(clippy::cast_possible_truncation)]
    fn push(&mut self, sample: f32) -> Result<()> {
        if !sample.is_finite() {
            return Err(ExecutorError::InvalidArgument(
                "nonfinite reconstructed sample",
            ));
        }
        #[cfg(test)]
        self.floats.push(sample);
        self.pcm
            .push((sample.clamp(-1.0, 1.0) * f32::from(i16::MAX)).round() as i16);
        Ok(())
    }
}

pub(super) struct IstftPlan {
    hop: usize,
    scale: f64,
    roots: Vec<Complex>,
    window: Vec<f32>,
    values: Vec<Complex>,
    scratch: Vec<Complex>,
}

impl IstftPlan {
    #[allow(clippy::cast_possible_truncation)]
    pub(super) fn new(n_fft: u32, hop: u32) -> Result<Self> {
        if n_fft < 2 || hop == 0 || hop > n_fft {
            return Err(ExecutorError::InvalidShape(
                "invalid synthesis window or hop",
            ));
        }
        // Bundle admission also bounds the aggregate against the caller's host budget.
        let n = n_fft as usize;
        let bytes_per_bin = 3 * size_of::<Complex>() + size_of::<f32>() + 2 * size_of::<Overlap>();
        if n > isize::MAX as usize / bytes_per_bin {
            return Err(ExecutorError::ResourceLimit(
                "inverse FFT workspace exceeds host limits",
            ));
        }
        let mut roots = Vec::with_capacity(n);
        let mut window = Vec::with_capacity(n);
        for i in 0..n_fft {
            let (im, re) = (TAU * f64::from(i) / f64::from(n_fft)).sin_cos();
            roots.push(Complex { re, im });
            window.push((0.5 * (1.0 - re)) as f32);
        }
        Ok(Self {
            hop: hop as usize,
            scale: 1.0 / f64::from(n_fft),
            roots,
            window,
            values: vec![Complex::default(); n],
            scratch: vec![Complex::default(); n],
        })
    }

    pub(super) fn start(&self) -> StreamingIstft {
        let n = self.window.len();
        StreamingIstft {
            overlap: Arc::new(vec![Overlap::default(); n]),
            head: 0,
            hop: self.hop,
            pending_left: (n - self.hop) / 2,
            rows: 0,
            emitted: 0,
            finished: false,
        }
    }

    fn unpack(&mut self, spectrum: Spectrum, frame: &[f32]) -> Result<()> {
        let n = self.values.len();
        let bins = n / 2 + 1;
        if frame.len() != 2 * bins {
            return Err(ExecutorError::InvalidShape(
                "one-sided spectrum width mismatch",
            ));
        }
        let (a, b) = frame.split_at(bins);
        for (k, (&first, &second)) in a.iter().zip(b).enumerate() {
            if !first.is_finite() || !second.is_finite() {
                return Err(ExecutorError::InvalidArgument("nonfinite spectrum"));
            }
            let mut value = match spectrum {
                Spectrum::Cartesian => Complex {
                    re: f64::from(first),
                    im: f64::from(second),
                },
                Spectrum::Polar => {
                    let magnitude = f64::from(first.exp());
                    if !magnitude.is_finite() {
                        return Err(ExecutorError::InvalidArgument(
                            "nonfinite spectral magnitude",
                        ));
                    }
                    let (sin, cos) = f64::from(second).sin_cos();
                    Complex {
                        re: magnitude * cos,
                        im: magnitude * sin,
                    }
                }
            };
            if k == 0 || k == n - k {
                value.im = 0.0;
            } else {
                self.values[n - k] = Complex {
                    re: value.re,
                    im: -value.im,
                };
            }
            self.values[k] = value;
        }
        Ok(())
    }

    #[allow(clippy::cast_possible_truncation)]
    pub(super) fn process(
        &mut self,
        stream: &mut StreamingIstft,
        spectrum: Spectrum,
        frame: &[f32],
        out: &mut Samples,
    ) -> Result<()> {
        if stream.finished {
            return Err(ExecutorError::InvalidArgument(
                "decoder stream already finished",
            ));
        }
        if stream.rows == u64::MAX / self.hop as u64 {
            return Err(ExecutorError::Overflow("decoded sample count exceeds u64"));
        }
        self.unpack(spectrum, frame)?;
        inverse_unscaled(&mut self.values, &mut self.scratch, &self.roots);

        let skip = stream.pending_left.min(self.hop);
        let (before, after) = Arc::make_mut(&mut stream.overlap).split_at_mut(stream.head);
        for (i, slot) in after.iter_mut().chain(before).enumerate() {
            let window = self.window[i];
            slot.weighted += (self.values[i].re * self.scale) as f32 * window;
            slot.weight += window * window;
            if !slot.weighted.is_finite() {
                return Err(ExecutorError::InvalidArgument(
                    "nonfinite inverse transform",
                ));
            }
            if i < self.hop {
                if i >= skip {
                    out.push(slot.normalized())?;
                }
                *slot = Overlap::default();
            }
        }
        stream.head = (stream.head + self.hop) % self.window.len();
        stream.pending_left -= skip;
        stream.rows += 1;
        stream.emitted += (self.hop - skip) as u64;
        Ok(())
    }
}

#[derive(Clone)]
pub(super) struct StreamingIstft {
    overlap: Arc<Vec<Overlap>>,
    head: usize,
    hop: usize,
    pending_left: usize,
    pub(super) rows: u64,
    emitted: u64,
    pub(super) finished: bool,
}

impl StreamingIstft {
    pub(super) fn finish(&mut self) -> Result<Samples> {
        if self.finished || self.rows == 0 {
            self.finished = true;
            return Ok(Samples::new(0));
        }
        // Of N-L remaining positions, trim ceil((N-L)/2) on the right and
        // whatever left padding the decoded hops haven't reached yet.
        let end = (self.overlap.len() - self.hop) / 2;
        let mut tail = Samples::new(end - self.pending_left);
        for i in self.pending_left..end {
            let slot = self.overlap[(self.head + i) % self.overlap.len()];
            tail.push(slot.normalized())?;
        }
        self.emitted += tail.pcm.len() as u64;
        debug_assert_eq!(self.emitted, self.rows * self.hop as u64);
        self.pending_left = 0;
        self.finished = true;
        Ok(tail)
    }
}

#[cfg(test)]
mod tests;
