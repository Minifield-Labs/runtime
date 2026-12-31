use minifield_engine_api::{
    CenteredSpectrumSpec, ExecutorError, HarmonicSpec, Result, TemporalWindowSpec,
};
use serde::Deserialize;
use serde_json::Value;

use super::super::{
    Object, Planner, array, exact_fields, integer, positive, required_object, role_limit,
    width_product,
};
use super::{affine, choice, positive_scalar, scalar};

pub(crate) struct HarmonicConfig {
    pub input_size: u32,
    pub width: u32,
    pub sample_rate: u32,
    pub frame_hop: u32,
    pub block_frames: u32,
    pub drain_frames: u32,
    pub input_right_kernel: u32,
    pub output_left_kernel: u32,
    pub pitch: PitchConfig,
    pub oscillator: OscillatorConfig,
    pub spectral: SpectralConfig,
    pub stages: Vec<HarmonicStage>,
    pub bank_kernels: Vec<u32>,
    pub pair_dilations: Vec<[u32; 2]>,
    pub snake_epsilon: f32,
    pub stage_slope: f32,
    pub output_slope: f32,
    pub output_limit: f32,
    pub pitch_left: u32,
    pub pitch_right: u32,
    pub decoder_right: u32,
    pub delay: u32,
    pub history: u32,
    pub spectral_rate: u32,
}

pub(crate) struct PitchConfig {
    pub width: u32,
    pub right_kernel: u32,
    pub left_kernels: Vec<u32>,
}

pub(crate) struct OscillatorConfig {
    pub partials: u32,
    pub amplitude: f32,
    pub voiced_threshold: f32,
    pub voiced_noise: f32,
    pub unvoiced_divisor: f32,
}

pub(crate) struct SpectralConfig {
    pub fft_size: u32,
    pub hop: u32,
    pub magnitude_limit: f32,
}

pub(crate) struct HarmonicStage {
    pub width: u32,
    pub repeat: u32,
    pub up_kernel: u32,
    pub reflect_left: u32,
    pub source_stride: u32,
    pub source_kernel: u32,
    pub source_left: u32,
    pub source_bank_kernel: u32,
}

impl PitchConfig {
    fn parse(fields: &Object, limit: u32) -> Result<Self> {
        exact_fields(
            fields,
            &[
                "width",
                "right_kernel",
                "left_kernels",
                "activation",
                "output",
                "weight_norm",
            ],
        )?;
        choice(fields, "activation", "elu")?;
        choice(fields, "output", "abs")?;
        choice(fields, "weight_norm", "per_output_f64")?;
        Ok(Self {
            width: positive(fields, "width")?,
            right_kernel: positive(fields, "right_kernel")?,
            left_kernels: array(fields, "left_kernels", limit)?,
        })
    }

    fn bind(&self, planner: &mut Planner<'_>, mut input: u32) -> Result<()> {
        let kernels = std::iter::once(self.right_kernel).chain(self.left_kernels.iter().copied());
        for (i, kernel) in kernels.enumerate() {
            let stem = format!("harmonic.pitch.layers.{i}");
            planner.dense(
                &format!("{stem}.direction"),
                [self.width, width_product(kernel, input)?],
            )?;
            planner.dense(&format!("{stem}.gain"), [self.width])?;
            planner.dense(&format!("{stem}.bias"), [self.width])?;
            input = self.width;
        }
        affine(planner, "harmonic.pitch.output", 1, self.width)
    }
}

impl OscillatorConfig {
    fn parse(fields: &Object) -> Result<Self> {
        exact_fields(
            fields,
            &[
                "phase",
                "mix_activation",
                "partials",
                "amplitude",
                "voiced_threshold",
                "voiced_noise",
                "unvoiced_divisor",
            ],
        )?;
        choice(fields, "phase", "frame_end_f64")?;
        choice(fields, "mix_activation", "tanh")?;
        Ok(Self {
            partials: positive(fields, "partials")?,
            amplitude: scalar(fields, "amplitude")?,
            voiced_threshold: scalar(fields, "voiced_threshold")?,
            voiced_noise: scalar(fields, "voiced_noise")?,
            unvoiced_divisor: positive_scalar(fields, "unvoiced_divisor")?,
        })
    }
}

impl SpectralConfig {
    fn parse(fields: &Object) -> Result<Self> {
        exact_fields(
            fields,
            &[
                "center",
                "window",
                "magnitude",
                "phase",
                "fft_size",
                "hop",
                "magnitude_limit",
            ],
        )?;
        choice(fields, "center", "reflect")?;
        choice(fields, "window", "periodic_hann")?;
        choice(fields, "magnitude", "exp")?;
        choice(fields, "phase", "sin")?;
        Ok(Self {
            fft_size: positive(fields, "fft_size")?,
            hop: positive(fields, "hop")?,
            magnitude_limit: positive_scalar(fields, "magnitude_limit")?,
        })
    }

    fn rate(&self, frame_hop: u32) -> Result<u32> {
        let transform = CenteredSpectrumSpec {
            fft_size: self.fft_size,
            hop: self.hop,
        };
        // Even a one-frame final suffix needs a valid reflection and exact crop.
        let [rows, _] = transform.spectrum_shape(u64::from(frame_hop))?;
        if transform.waveform_shape(rows, self.magnitude_limit)?[0] != u64::from(frame_hop) {
            return Err(ExecutorError::InvalidShape("nonintegral spectral rate"));
        }
        Ok(frame_hop / self.hop)
    }
}

impl HarmonicStage {
    fn parse(value: &Value) -> Result<Self> {
        let fields = value
            .as_object()
            .ok_or(ExecutorError::InvalidArgument("harmonic stage"))?;
        exact_fields(
            fields,
            &[
                "width",
                "repeat",
                "up_kernel",
                "reflect_left",
                "source_stride",
                "source_kernel",
                "source_left",
                "source_bank_kernel",
            ],
        )?;
        Ok(Self {
            width: positive(fields, "width")?,
            repeat: positive(fields, "repeat")?,
            up_kernel: positive(fields, "up_kernel")?,
            reflect_left: integer(fields, "reflect_left")?,
            source_stride: positive(fields, "source_stride")?,
            source_kernel: positive(fields, "source_kernel")?,
            source_left: integer(fields, "source_left")?,
            source_bank_kernel: positive(fields, "source_bank_kernel")?,
        })
    }

    fn check_alignment(&self, scale: u32, rate: u32, last: bool) -> Result<()> {
        let down = TemporalWindowSpec {
            kernel: self.source_kernel.into(),
            stride: self.source_stride.into(),
            dilation: 1,
            repeat: 1,
            pad_left: self.source_left.into(),
            pad_right: 0,
        };
        // Matching slopes and one intercept proves equality for every frame count.
        // The centered spectrum has one extra row, restored at the last fusion.
        if width_product(scale, self.source_stride)? != rate
            || self.reflect_left != u32::from(last)
            || self.reflect_left >= scale
            || down.output_rows(u64::from(rate) + 1)?
                != u64::from(scale) + u64::from(self.reflect_left)
        {
            return Err(ExecutorError::InvalidShape("unaligned source injection"));
        }
        Ok(())
    }
}

fn add(a: u32, b: u32) -> Result<u32> {
    a.checked_add(b)
        .ok_or(ExecutorError::Overflow("harmonic frame extent"))
}

fn list<'a>(fields: &'a Object, name: &'static str, limit: usize) -> Result<&'a [Value]> {
    fields
        .get(name)
        .and_then(Value::as_array)
        .filter(|items| !items.is_empty() && items.len() <= limit)
        .map(Vec::as_slice)
        .ok_or(ExecutorError::InvalidArgument(name))
}

impl HarmonicConfig {
    fn check_fields(fields: &Object) -> Result<()> {
        exact_fields(
            fields,
            &[
                "input_size",
                "width",
                "sample_rate",
                "frame_hop",
                "block_frames",
                "drain_frames",
                "input_right_kernel",
                "output_left_kernel",
                "pitch",
                "oscillator",
                "spectral",
                "stages",
                "bank_kernels",
                "pair_dilations",
                "snake_epsilon",
                "stage_slope",
                "output_slope",
                "output_limit",
            ],
        )
    }

    pub(super) fn plan(planner: &mut Planner<'_>, fields: &Object) -> Result<Self> {
        Self::check_fields(fields)?;
        let limit = role_limit(planner.limits);
        let max_items = u32::try_from(limit).map_err(|_| ExecutorError::Overflow("role limit"))?;
        let pitch = PitchConfig::parse(required_object(fields, "pitch")?, max_items)?;
        let bank_kernels = array(fields, "bank_kernels", max_items)?;
        let pairs = list(fields, "pair_dilations", limit)?;
        let stages = list(fields, "stages", limit)?;
        // Four biased projections, three roles per normalized layer, two biased
        // stage projections and two alpha/weight/bias triples per residual pair.
        let roles = pairs
            .len()
            .checked_mul(bank_kernels.len() + 1)
            .and_then(|n| n.checked_mul(6))
            .and_then(|n| n.checked_add(4))
            .and_then(|n| n.checked_mul(stages.len()))
            .and_then(|n| n.checked_add(8 + 3 * (pitch.left_kernels.len() + 1)));
        if roles.is_none_or(|n| n > limit) {
            return Err(ExecutorError::ResourceLimit("harmonic role count"));
        }
        let pair_dilations = pairs
            .iter()
            .map(|pair| {
                <[u32; 2]>::deserialize(pair)
                    .ok()
                    .filter(|pair| !pair.contains(&0))
                    .ok_or(ExecutorError::InvalidArgument("pair_dilations"))
            })
            .collect::<Result<Vec<_>>>()?;
        let spectral = SpectralConfig::parse(required_object(fields, "spectral")?)?;
        let frame_hop = positive(fields, "frame_hop")?;
        let spectral_rate = spectral.rate(frame_hop)?;
        let pitch_right = pitch.right_kernel - 1;
        let pitch_left = pitch
            .left_kernels
            .iter()
            .try_fold(0, |n, k| add(n, k - 1))?;
        let input_right_kernel = positive(fields, "input_right_kernel")?;
        let drain_frames = positive(fields, "drain_frames")?;
        let decoder_right = add(input_right_kernel - 1, drain_frames)?;
        let output_left_kernel = positive(fields, "output_left_kernel")?;
        let stages = stages
            .iter()
            .map(HarmonicStage::parse)
            .collect::<Result<Vec<_>>>()?;
        let history = spectral.history(
            spectral_rate,
            frame_hop,
            &stages,
            &bank_kernels,
            &pair_dilations,
            output_left_kernel,
        )?;
        let config = Self {
            input_size: positive(fields, "input_size")?,
            width: positive(fields, "width")?,
            sample_rate: positive(fields, "sample_rate")?,
            frame_hop,
            block_frames: positive(fields, "block_frames")?,
            drain_frames,
            input_right_kernel,
            output_left_kernel,
            pitch,
            oscillator: OscillatorConfig::parse(required_object(fields, "oscillator")?)?,
            spectral,
            stages,
            bank_kernels,
            pair_dilations,
            snake_epsilon: scalar(fields, "snake_epsilon")?,
            stage_slope: scalar(fields, "stage_slope")?,
            output_slope: scalar(fields, "output_slope")?,
            output_limit: positive_scalar(fields, "output_limit")?,
            pitch_left,
            pitch_right,
            decoder_right,
            delay: add(pitch_right, decoder_right)?,
            history,
            spectral_rate,
        };
        config.validate()?;
        config.bind(planner)?;
        Ok(config)
    }

    fn validate(&self) -> Result<()> {
        HarmonicSpec {
            sample_rate: self.sample_rate,
            hop: self.frame_hop,
            voiced_threshold: self.oscillator.voiced_threshold,
            amplitude: self.oscillator.amplitude,
            voiced_noise: self.oscillator.voiced_noise,
            unvoiced_divisor: self.oscillator.unvoiced_divisor,
        }
        .validate()?;
        if self.oscillator.partials > 1 << f32::MANTISSA_DIGITS
            || self.stage_slope < 0.0
            || self.output_slope < 0.0
            || self.output_limit > 1.0
            || self.snake_epsilon <= 0.0
        {
            return Err(ExecutorError::InvalidArgument("harmonic parameters"));
        }
        let source = add(self.history, self.decoder_right)?;
        let mel = add(source.max(self.pitch_left), self.pitch_right)?;
        add(mel, self.block_frames)?;
        let decode = add(add(self.history, self.drain_frames)?, self.block_frames)?;
        add(width_product(decode, self.spectral_rate)?, 1)?;
        width_product(add(self.delay, self.block_frames)?, self.frame_hop)?;
        Ok(())
    }

    fn bind(&self, planner: &mut Planner<'_>) -> Result<()> {
        self.pitch.bind(planner, self.input_size)?;
        affine(planner, "harmonic.mix", 1, self.oscillator.partials)?;
        affine(
            planner,
            "harmonic.input",
            self.width,
            width_product(self.input_right_kernel, self.input_size)?,
        )?;
        let columns = self.spectral.fft_size + 2;
        let mut input = self.width;
        for (i, stage) in self.stages.iter().enumerate() {
            let stem = format!("harmonic.stages.{i}");
            affine(
                planner,
                &format!("{stem}.up"),
                stage.width,
                width_product(stage.up_kernel, input)?,
            )?;
            affine(
                planner,
                &format!("{stem}.down"),
                stage.width,
                width_product(stage.source_kernel, columns)?,
            )?;
            let banks = std::iter::once((format!("{stem}.source_bank"), stage.source_bank_kernel))
                .chain(
                    self.bank_kernels
                        .iter()
                        .enumerate()
                        .map(|(j, &kernel)| (format!("{stem}.banks.{j}"), kernel)),
                );
            for (bank, kernel) in banks {
                let channels = width_product(kernel, stage.width)?;
                for pair in 0..self.pair_dilations.len() {
                    for side in ["first", "second"] {
                        let layer = format!("{bank}.pairs.{pair}.{side}");
                        planner.dense(&format!("{layer}.alpha"), [stage.width])?;
                        affine(planner, &layer, stage.width, channels)?;
                    }
                }
            }
            input = stage.width;
        }
        affine(
            planner,
            "harmonic.output",
            columns,
            width_product(self.output_left_kernel, input)?,
        )
    }
}

impl SpectralConfig {
    fn history(
        &self,
        rate: u32,
        frame_hop: u32,
        stages: &[HarmonicStage],
        banks: &[u32],
        pairs: &[[u32; 2]],
        output_kernel: u32,
    ) -> Result<u32> {
        let dilation = pairs.iter().flatten().try_fold(0, |n, &d| add(n, d))?;
        let widest = banks
            .iter()
            .copied()
            .max()
            .ok_or(ExecutorError::InvalidShape("empty banks"))?;
        let parallel = width_product(widest - 1, dilation)?;
        // Accumulate in sample units, not rounded frame counts. Both paths
        // through a fusion share the same suffix, so take their maximum.
        let mut samples = 0_u64;
        let mut scale = 1;
        for (i, stage) in stages.iter().enumerate() {
            scale = width_product(scale, stage.repeat)?;
            stage.check_alignment(scale, rate, i + 1 == stages.len())?;
            let step = frame_hop / scale;
            let up = u64::from(stage.up_kernel - 1) * u64::from(step);
            let down = u64::from(stage.source_kernel - 1) * u64::from(self.hop);
            let bank = width_product(stage.source_bank_kernel - 1, dilation)?;
            let source = (down + u64::from(self.fft_size))
                .checked_add(u64::from(bank) * u64::from(step))
                .ok_or(ExecutorError::Overflow("harmonic source history"))?;
            samples = samples
                .checked_add(up)
                .map(|n| n.max(source))
                .and_then(|n| n.checked_add(u64::from(parallel) * u64::from(step)))
                .ok_or(ExecutorError::Overflow("harmonic history"))?;
        }
        if scale != rate {
            return Err(ExecutorError::InvalidShape("harmonic upsampling rate"));
        }
        // The output filter contributes its left taps plus the reflected row.
        let tail = u64::from(output_kernel) * u64::from(self.hop) + u64::from(self.fft_size);
        let frames = samples
            .checked_add(tail)
            .and_then(|n| u32::try_from(n.div_ceil(u64::from(frame_hop))).ok())
            .ok_or(ExecutorError::Overflow("harmonic history"))?;
        add(frames, 2)
    }
}
