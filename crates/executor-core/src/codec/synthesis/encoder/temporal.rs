use minifield_engine_api::{
    AllocationClass::Scratch, EncoderOps, Result, SignalActivation, TemporalWindowSpec,
};

use super::{Device, Rate, Stack, Stage, SynthesisPlan, Tensor};
use crate::{codec::synthesis::history, session::schema::synthesis::FlowConfig};

pub(super) fn embed<B: EncoderOps>(
    d: &mut Device<'_, B>,
    plan: &SynthesisPlan,
    codes: &[u32],
) -> Result<Stage<B>> {
    let rows = codes.len() as u64;
    let embedding = d.gather("flow.embedding.weight", codes)?;
    let input = project(d, &plan.flow, &embedding, rows, Rate::Code)?;
    Ok(Stage::Right(input, rows))
}

pub(super) fn project<B: EncoderOps>(
    d: &mut Device<'_, B>,
    flow: &FlowConfig,
    input: &B::Buffer,
    rows: u64,
    rate: Rate,
) -> Result<Tensor<B>> {
    let width = u64::from(flow.encoder.hidden_size);
    let stem = format!("flow.encoder.{}.input", rate.name());
    let projected = d.linear(&format!("{stem}.weight"), input, rows)?;
    let norm = d.norm(
        &format!("{stem}_norm"),
        &projected,
        rows,
        width,
        flow.encoder.norm_eps,
    )?;
    let shape = [rows, width];
    let zero = d.zeros(&shape, Scratch)?;
    #[expect(
        clippy::cast_precision_loss,
        reason = "input scaling takes the square root in F32"
    )]
    let scale = (width as f32).sqrt();
    d.make(&shape, Scratch, |b, out| {
        b.scaled_add(out, &zero, &norm, scale)
    })
}

fn window(kernel: u64) -> TemporalWindowSpec {
    TemporalWindowSpec {
        kernel,
        stride: 1,
        dilation: 1,
        repeat: 1,
        pad_left: 0,
        pad_right: 0,
    }
}

pub(super) fn right<B: EncoderOps>(
    d: &mut Device<'_, B>,
    flow: &FlowConfig,
    input: Tensor<B>,
    rows: u64,
    fresh: u64,
) -> Result<Stage<B>> {
    let width = u64::from(flow.encoder.hidden_size);
    let lookahead = u64::from(flow.lookahead);
    // Only the last call pads. These zeros enter after projection and scaling.
    let spec = TemporalWindowSpec {
        pad_right: fresh + lookahead - rows,
        ..window(lookahead + 1)
    };
    let right = d.temporal("flow.encoder.lookahead.right", &input, rows, width, spec)?;
    let active = d.signal(
        &right,
        fresh,
        width,
        SignalActivation::LeakyRelu {
            negative_slope: flow.encoder.negative_slope,
        },
    )?;
    let skip = if fresh == rows {
        input
    } else {
        d.span(&input, 0, &[fresh, width], Scratch)?
    };
    Ok(Stage::Left(skip, active))
}

pub(super) fn repeat<B: EncoderOps>(
    d: &mut Device<'_, B>,
    flow: &FlowConfig,
    input: Tensor<B>,
    frames: u64,
) -> Result<Tensor<B>> {
    if flow.frames_per_code == 1 {
        return Ok(input);
    }
    // Retain the tail in frame units, even for a kernel spanning a partial code.
    let spec = TemporalWindowSpec {
        repeat: flow.frames_per_code.into(),
        ..window(1)
    };
    d.make(
        &[frames, flow.encoder.hidden_size.into()],
        Scratch,
        |b, out| b.temporal_windows(out, &input, spec, 0),
    )
}

pub(super) fn left<B: EncoderOps>(
    d: &mut Device<'_, B>,
    flow: &FlowConfig,
    prior: &Stack<B>,
    next: &mut Stack<B>,
    input: Tensor<B>,
    rows: u64,
    rate: Rate,
) -> Result<Tensor<B>> {
    let width = u64::from(flow.encoder.hidden_size);
    let (stem, taps) = match rate {
        Rate::Code => (
            "flow.encoder.lookahead.left",
            flow.encoder.lookahead_left_kernel,
        ),
        Rate::Frame => ("flow.encoder.upsample", flow.encoder.upsample_kernel),
    };
    let kernel = u64::from(taps);
    let (old, count) = prior
        .tail
        .as_ref()
        .map_or((None, 0), |(buffer, n)| (Some(buffer.as_ref()), *n));
    if kernel > 1 {
        next.tail = Some(history::tail(
            d,
            old,
            count,
            &input,
            rows,
            width,
            kernel - 1,
        )?);
    }
    let joined = match old {
        Some(buffer) => history::join(d, width, &[(buffer, 0, count), (&input, 0, rows)], Scratch)?,
        None => input,
    };
    let spec = TemporalWindowSpec {
        pad_left: kernel - 1 - count,
        ..window(kernel)
    };
    d.temporal(stem, &joined, count + rows, width, spec)
}
