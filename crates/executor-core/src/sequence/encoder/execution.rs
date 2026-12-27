//! Pointer adapter over the shared recorder's normalized device rows.

use super::{EncoderInput, EncoderTypedWeights, PointerWeightRole};
use crate::sequence::executor::scratch::{Scratch, compute};
use minifield_engine_api::{EncoderOps, ExecutorError, RectCopy2d, Result, Shape, TokenIds};

fn mask_padding<B: EncoderOps>(
    backend: &mut B,
    scratch: &mut Scratch<B::Buffer>,
    input: &EncoderInput,
    normalized: usize,
    hidden_shape: Shape,
) -> Result<usize> {
    if !input.segments.ids().contains(&0) {
        return Ok(normalized);
    }
    let channels = usize::try_from(hidden_shape.dim(1)?)
        .map_err(|_| ExecutorError::Overflow("encoder hidden width exceeds usize"))?;
    let mut mask = Vec::new();
    let elements = usize::try_from(hidden_shape.element_count()?)
        .map_err(|_| ExecutorError::Overflow("encoder mask size exceeds usize"))?;
    mask.try_reserve_exact(elements)
        .map_err(|_| ExecutorError::ResourceLimit("encoder final mask allocation failed"))?;
    for &segment in input.segments.ids() {
        mask.extend(std::iter::repeat_n(
            if segment == 0 { 0.0 } else { 1.0 },
            channels,
        ));
    }
    // Host uploads precede pending GPU dispatches, so the mask needs fresh storage.
    let mask_index = scratch.upload(backend, hidden_shape, &mask)?;
    let encoded = compute(
        backend,
        scratch,
        hidden_shape,
        |backend, output, buffers| {
            backend.multiply(
                output,
                buffers.buffer(normalized)?,
                buffers.buffer(mask_index)?,
            )
        },
    )?;
    scratch.release(normalized)?;
    scratch.release(mask_index)?;
    Ok(encoded)
}

pub(super) fn project<B: EncoderOps>(
    backend: &mut B,
    weights: &EncoderTypedWeights<B::Buffer>,
    input: &EncoderInput,
    scratch: &mut Scratch<B::Buffer>,
    normalized: usize,
) -> Result<usize> {
    let rows = input.token_ids.len() as u64;
    let hidden = u64::from(weights.config().backbone.hidden_size);
    let encoded = mask_padding(
        backend,
        scratch,
        input,
        normalized,
        Shape::new(&[rows, hidden])?,
    )?;
    let queries: Vec<u32> = input
        .questions
        .iter()
        .map(|question| question.query_index)
        .collect();
    let questions = u64::try_from(queries.len())
        .map_err(|_| ExecutorError::Overflow("pointer questions exceed u64"))?;
    let asked = compute(
        backend,
        scratch,
        Shape::new(&[questions, hidden])?,
        |backend, output, buffers| {
            backend.gather_rows(output, buffers.buffer(encoded)?, TokenIds::Host(&queries))
        },
    )?;
    let pointer = u64::from(weights.config().pointer_width);
    let mut scores = [0; 2];
    for (score, (query_role, key_role)) in scores.iter_mut().zip([
        (PointerWeightRole::StartQuery, PointerWeightRole::StartKey),
        (PointerWeightRole::EndQuery, PointerWeightRole::EndKey),
    ]) {
        let query = compute(
            backend,
            scratch,
            Shape::new(&[questions, pointer])?,
            |backend, output, buffers| {
                backend.linear(output, buffers.buffer(asked)?, weights.pointer(query_role)?)
            },
        )?;
        let key = compute(
            backend,
            scratch,
            Shape::new(&[rows, pointer])?,
            |backend, output, buffers| {
                backend.linear(output, buffers.buffer(encoded)?, weights.pointer(key_role)?)
            },
        )?;
        *score = compute(
            backend,
            scratch,
            Shape::new(&[questions, rows])?,
            |backend, output, buffers| {
                backend.linear(output, buffers.buffer(query)?, buffers.buffer(key)?)
            },
        )?;
        scratch.release(query)?;
        scratch.release(key)?;
    }
    scratch.release(encoded)?;
    scratch.release(asked)?;
    let output = compute(
        backend,
        scratch,
        Shape::new(&[questions * 2, rows])?,
        |backend, output, buffers| {
            backend.copy_rect_2d(
                output,
                buffers.buffer(scores[0])?,
                RectCopy2d::new(0, 0, 0, 0, questions, rows),
            )?;
            backend.copy_rect_2d(
                output,
                buffers.buffer(scores[1])?,
                RectCopy2d::new(0, 0, questions, 0, questions, rows),
            )
        },
    )?;
    scratch.release(scores[0])?;
    scratch.release(scores[1])?;
    Ok(output)
}
