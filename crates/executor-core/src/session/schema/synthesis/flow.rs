//! Two-rate relative encoder and guided, adaptive flow estimator.

use minifield_engine_api::{ExecutorError, Result};
use serde_json::Value;

use super::{
    super::{Object, Planner, exact_fields, positive, required_object, role_limit, width_product},
    affine, choice, scalar,
};

pub(crate) struct FlowConfig {
    pub vocab_size: u32,
    pub speaker_size: u32,
    pub speaker_l2_eps: f32,
    pub feature_size: u32,
    pub frames_per_code: u32,
    pub lookahead: u32,
    pub encoder: FlowEncoder,
    pub estimator: Estimator,
    pub solver: Solver,
}

pub(crate) struct FlowEncoder {
    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub num_attention_heads: u32,
    pub code_layers: u32,
    pub frame_layers: u32,
    pub history_codes: u32,
    pub lookahead_left_kernel: u32,
    pub upsample_kernel: u32,
    pub negative_slope: f32,
    pub position_base: f32,
    pub norm_eps: f32,
    pub block_norm_eps: f32,
}

pub(crate) struct Estimator {
    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub num_attention_heads: u32,
    pub head_dim: u32,
    pub num_hidden_layers: u32,
    pub history_frames: u32,
    pub conv_kernel: u32,
    pub conv_norm_eps: f32,
    pub adaptive_norm_eps: f32,
    pub qk_norm_eps: f32,
    pub time_size: u32,
    pub time_base: f32,
    pub time_scale: f32,
}

pub(crate) struct Solver {
    pub steps: u32,
    pub guidance: f32,
    pub noise_scale: f32,
}

impl FlowConfig {
    pub(super) fn plan(planner: &mut Planner<'_>, fields: &Object) -> Result<Self> {
        exact_fields(
            fields,
            &[
                "dtype",
                "vocab_size",
                "speaker_size",
                "speaker_l2_eps",
                "feature_size",
                "frames_per_code",
                "lookahead",
                "encoder",
                "estimator",
                "solver",
            ],
        )?;
        choice(fields, "dtype", "float32")?;
        let flow = Self {
            vocab_size: positive(fields, "vocab_size")?,
            speaker_size: positive(fields, "speaker_size")?,
            speaker_l2_eps: scalar(fields, "speaker_l2_eps")?,
            feature_size: positive(fields, "feature_size")?,
            frames_per_code: positive(fields, "frames_per_code")?,
            lookahead: positive(fields, "lookahead")?,
            encoder: FlowEncoder::parse(required_object(fields, "encoder")?)?,
            estimator: Estimator::parse(required_object(fields, "estimator")?)?,
            solver: Solver::parse(required_object(fields, "solver")?)?,
        };
        if flow.speaker_l2_eps <= 0.0 || flow.vocab_size > 1 << 24 {
            return Err(ExecutorError::InvalidArgument(
                "invalid speaker normalization or float code range",
            ));
        }
        if width_product(flow.encoder.history_codes, flow.frames_per_code)?
            != flow.estimator.history_frames
        {
            return Err(ExecutorError::InvalidShape(
                "inconsistent flow history rates",
            ));
        }
        // Every block includes four biased attention and two biased FFN projections.
        let blocks = u64::from(flow.encoder.code_layers)
            + u64::from(flow.encoder.frame_layers)
            + u64::from(flow.estimator.num_hidden_layers);
        if blocks > (role_limit(planner.limits) / 12) as u64 {
            return Err(ExecutorError::ResourceLimit("flow layer inventory"));
        }
        planner.dense(
            "flow.embedding.weight",
            [flow.vocab_size, flow.encoder.hidden_size],
        )?;
        affine(
            planner,
            "flow.speaker",
            flow.feature_size,
            flow.speaker_size,
        )?;
        flow.encoder
            .bind(planner, flow.lookahead, flow.feature_size)?;
        flow.estimator.bind(planner, flow.feature_size)?;
        Ok(flow)
    }
}

impl FlowEncoder {
    fn parse(fields: &Object) -> Result<Self> {
        exact_fields(
            fields,
            &[
                "attention_visibility",
                "block_norm_eps",
                "cache_order",
                "code_layers",
                "feed_forward_activation",
                "final_padding",
                "frame_layers",
                "hidden_size",
                "history_codes",
                "input_scale",
                "intermediate_size",
                "lookahead_left_kernel",
                "negative_slope",
                "norm_eps",
                "num_attention_heads",
                "position_base",
                "position_embedding",
                "upsample_kernel",
                "upsampling",
            ],
        )?;
        choice(fields, "attention_visibility", "append")?;
        choice(fields, "cache_order", "old_first")?;
        choice(fields, "feed_forward_activation", "silu")?;
        choice(fields, "final_padding", "zero_after_input_scale")?;
        choice(fields, "input_scale", "sqrt_width")?;
        choice(fields, "position_embedding", "relative_shift")?;
        choice(fields, "upsampling", "nearest_left_conv")?;
        let encoder = Self {
            hidden_size: positive(fields, "hidden_size")?,
            intermediate_size: positive(fields, "intermediate_size")?,
            num_attention_heads: positive(fields, "num_attention_heads")?,
            code_layers: positive(fields, "code_layers")?,
            frame_layers: positive(fields, "frame_layers")?,
            history_codes: positive(fields, "history_codes")?,
            lookahead_left_kernel: positive(fields, "lookahead_left_kernel")?,
            upsample_kernel: positive(fields, "upsample_kernel")?,
            negative_slope: scalar(fields, "negative_slope")?,
            position_base: scalar(fields, "position_base")?,
            norm_eps: scalar(fields, "norm_eps")?,
            block_norm_eps: scalar(fields, "block_norm_eps")?,
        };
        if !encoder.hidden_size.is_multiple_of(2)
            || !encoder
                .hidden_size
                .is_multiple_of(encoder.num_attention_heads)
            || encoder.negative_slope < 0.0
            || encoder.position_base <= 0.0
            || encoder.norm_eps <= 0.0
            || encoder.block_norm_eps <= 0.0
        {
            return Err(ExecutorError::InvalidArgument("invalid flow encoder"));
        }
        Ok(encoder)
    }

    fn bind(&self, planner: &mut Planner<'_>, lookahead: u32, features: u32) -> Result<()> {
        let width = self.hidden_size;
        let right = lookahead
            .checked_add(1)
            .ok_or(ExecutorError::Overflow("lookahead kernel"))?;
        for (stem, taps) in [
            ("flow.encoder.lookahead.right", right),
            ("flow.encoder.lookahead.left", self.lookahead_left_kernel),
            ("flow.encoder.upsample", self.upsample_kernel),
        ] {
            affine(planner, stem, width, width_product(taps, width)?)?;
        }
        let heads = self.num_attention_heads;
        for (rate, layers) in [("code", self.code_layers), ("frame", self.frame_layers)] {
            affine(planner, &format!("flow.encoder.{rate}.input"), width, width)?;
            norm(planner, &format!("flow.encoder.{rate}.input_norm"), width)?;
            for index in 0..layers {
                let stem = format!("flow.encoder.{rate}.layers.{index}");
                projections(planner, &stem, width, self.intermediate_size)?;
                for name in ["attention_norm", "ffn_norm"] {
                    norm(planner, &format!("{stem}.{name}"), width)?;
                }
                planner.dense(
                    &format!("{stem}.attention.position_proj.weight"),
                    [width, width],
                )?;
                for name in ["content_bias", "position_bias"] {
                    planner.dense(&format!("{stem}.attention.{name}"), [heads, width / heads])?;
                }
            }
        }
        norm(planner, "flow.encoder.output_norm", width)?;
        affine(planner, "flow.encoder.output", features, width)
    }
}

impl Estimator {
    fn parse(fields: &Object) -> Result<Self> {
        exact_fields(
            fields,
            &[
                "adaptive_norm_eps",
                "attention_visibility",
                "block_order",
                "cache_order",
                "conv_activation",
                "conv_kernel",
                "conv_norm_eps",
                "feed_forward_activation",
                "head_dim",
                "hidden_size",
                "history_frames",
                "input_order",
                "intermediate_size",
                "modulation_activation",
                "modulation_order",
                "num_attention_heads",
                "num_hidden_layers",
                "qk_norm_eps",
                "time_activation",
                "time_base",
                "time_basis",
                "time_scale",
                "time_size",
            ],
        )?;
        choice(fields, "attention_visibility", "append")?;
        choice(fields, "cache_order", "new_first")?;
        choice(fields, "conv_activation", "mish")?;
        choice(fields, "feed_forward_activation", "gelu_tanh")?;
        choice(fields, "modulation_activation", "silu")?;
        choice(fields, "time_activation", "silu")?;
        choice(fields, "time_basis", "cos_then_sin")?;
        order(
            fields,
            "input_order",
            &["state", "mean", "speaker", "condition"],
        )?;
        order(
            fields,
            "block_order",
            &["attention", "convolution", "feed_forward"],
        )?;
        order(
            fields,
            "modulation_order",
            &["attention", "feed_forward", "convolution"],
        )?;
        let estimator = Self {
            hidden_size: positive(fields, "hidden_size")?,
            intermediate_size: positive(fields, "intermediate_size")?,
            num_attention_heads: positive(fields, "num_attention_heads")?,
            head_dim: positive(fields, "head_dim")?,
            num_hidden_layers: positive(fields, "num_hidden_layers")?,
            history_frames: positive(fields, "history_frames")?,
            conv_kernel: positive(fields, "conv_kernel")?,
            conv_norm_eps: scalar(fields, "conv_norm_eps")?,
            adaptive_norm_eps: scalar(fields, "adaptive_norm_eps")?,
            qk_norm_eps: scalar(fields, "qk_norm_eps")?,
            time_size: positive(fields, "time_size")?,
            time_base: scalar(fields, "time_base")?,
            time_scale: scalar(fields, "time_scale")?,
        };
        if width_product(estimator.num_attention_heads, estimator.head_dim)?
            != estimator.hidden_size
            || !estimator.time_size.is_multiple_of(2)
            || estimator.time_base <= 0.0
            || estimator.time_scale <= 0.0
            || estimator.conv_norm_eps <= 0.0
            || estimator.adaptive_norm_eps <= 0.0
            || estimator.qk_norm_eps <= 0.0
        {
            return Err(ExecutorError::InvalidArgument("invalid flow estimator"));
        }
        Ok(estimator)
    }

    fn bind(&self, planner: &mut Planner<'_>, features: u32) -> Result<()> {
        let width = self.hidden_size;
        let window = width_product(self.conv_kernel, width)?;
        // Three branches each receive a shift, scale and gate. The output has no gate.
        let modulation = width_product(9, width)?;
        affine(
            planner,
            "flow.estimator.input",
            width,
            width_product(4, features)?,
        )?;
        affine(planner, "flow.estimator.time_in", width, self.time_size)?;
        affine(planner, "flow.estimator.time_out", width, width)?;
        for index in 0..self.num_hidden_layers {
            let stem = format!("flow.estimator.layers.{index}");
            projections(planner, &stem, width, self.intermediate_size)?;
            affine(planner, &format!("{stem}.modulation"), modulation, width)?;
            for name in ["q_norm", "k_norm"] {
                norm(planner, &format!("{stem}.attention.{name}"), self.head_dim)?;
            }
            for name in ["input", "output"] {
                affine(
                    planner,
                    &format!("{stem}.convolution.{name}"),
                    width,
                    window,
                )?;
            }
            norm(planner, &format!("{stem}.convolution.norm"), width)?;
        }
        affine(
            planner,
            "flow.estimator.output_modulation",
            width_product(2, width)?,
            width,
        )?;
        affine(planner, "flow.estimator.output", features, width)
    }
}

impl Solver {
    fn parse(fields: &Object) -> Result<Self> {
        exact_fields(
            fields,
            &[
                "guidance",
                "method",
                "noise_offset",
                "noise_scale",
                "schedule",
                "steps",
            ],
        )?;
        choice(fields, "method", "euler")?;
        choice(fields, "noise_offset", "retained_frames")?;
        choice(fields, "schedule", "one_minus_half_cosine")?;
        let solver = Self {
            steps: positive(fields, "steps")?,
            guidance: scalar(fields, "guidance")?,
            noise_scale: scalar(fields, "noise_scale")?,
        };
        if solver.guidance < 0.0 || solver.noise_scale < 0.0 {
            return Err(ExecutorError::InvalidArgument("negative flow solver scale"));
        }
        Ok(solver)
    }
}

fn order(fields: &Object, name: &'static str, expected: &[&str]) -> Result<()> {
    if fields
        .get(name)
        .and_then(Value::as_array)
        .is_some_and(|items| items.as_slice() == expected)
    {
        Ok(())
    } else {
        Err(ExecutorError::InvalidArgument(name))
    }
}

fn norm(planner: &mut Planner<'_>, stem: &str, width: u32) -> Result<()> {
    planner.dense(&format!("{stem}.weight"), [width])?;
    planner.dense(&format!("{stem}.bias"), [width])
}

fn projections(planner: &mut Planner<'_>, stem: &str, width: u32, inner: u32) -> Result<()> {
    for name in ["q_proj", "k_proj", "v_proj", "out_proj"] {
        affine(planner, &format!("{stem}.attention.{name}"), width, width)?;
    }
    affine(planner, &format!("{stem}.feed_forward.input"), inner, width)?;
    affine(
        planner,
        &format!("{stem}.feed_forward.output"),
        width,
        inner,
    )
}
