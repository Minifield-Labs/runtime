//! Explicit, submission-local verification arithmetic.
use crate::{
    ExecutorError, GatedShortConvSpec, GqaSpec, InferenceOps, PackedHeadSpec, Result, RotarySpec,
};

/// Eager numerical failures. By default a failure invalidates the causal
/// suffix; independent decode rows instead retain their own first failure.
#[derive(Default, Debug)]
pub struct VerificationStatus {
    failure: Option<(usize, ExecutorError)>,
    independent: Option<Box<[Option<ExecutorError>]>>,
}

impl VerificationStatus {
    /// Track unrelated inputs with dense indices in `0..rows`.
    #[must_use]
    pub fn independent(rows: usize) -> Self {
        Self {
            failure: None,
            independent: Some(vec![None; rows].into_boxed_slice()),
        }
    }

    #[must_use]
    pub fn is_independent(&self) -> bool {
        self.independent.is_some()
    }

    /// Record only row-local arithmetic errors after validating all operands.
    pub fn record(&mut self, row: usize, error: ExecutorError) -> Result<()> {
        if let Some(rows) = &mut self.independent {
            rows.get_mut(row)
                .ok_or(ExecutorError::OutOfBounds("invalid independent decode row"))?
                .get_or_insert(error);
        } else if self.failure.as_ref().is_none_or(|(first, _)| row < *first) {
            self.failure = Some((row, error));
        }
        Ok(())
    }

    /// Validate the independent row or the causal prefix ending there.
    pub fn check(&self, row: usize) -> Result<()> {
        if let Some(rows) = &self.independent {
            return rows
                .get(row)
                .ok_or(ExecutorError::OutOfBounds("invalid independent decode row"))?
                .clone()
                .map_or(Ok(()), Err);
        }
        match &self.failure {
            Some((first, error)) if row >= *first => Err(error.clone()),
            _ => Ok(()),
        }
    }
}

/// Explicit decode-order opt-in. See [`DecodeBatchOps`] for the row error contract.
#[allow(clippy::too_many_arguments)]
pub trait DecodeDenseOps: InferenceOps {
    fn verify_linear(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        weight: &Self::Buffer,
        _status: &mut VerificationStatus,
    ) -> Result<()> {
        self.linear(output, input, weight)
    }
}
/// Explicit decode-order opt-in. See [`DecodeBatchOps`] for the row error contract.
#[allow(clippy::too_many_arguments)]
pub trait DecodePackedOps: InferenceOps {
    fn verify_packed_linear(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        codes: &Self::Buffer,
        scales: &Self::Buffer,
        _status: &mut VerificationStatus,
    ) -> Result<()> {
        self.packed_linear(output, input, codes, scales)
    }
    /// Score canonical vocabulary rows in one-token reduction order, without
    /// optional activation quantization. Preserve row-local numerical failures.
    fn verify_packed_head_linear(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        codes: &Self::Buffer,
        scales: &Self::Buffer,
        status: &mut VerificationStatus,
    ) -> Result<()> {
        self.verify_packed_linear(output, input, codes, scales, status)
    }
    fn verify_packed_linear_pair(
        &self,
        out_a: &mut Self::Buffer,
        out_b: &mut Self::Buffer,
        input: &Self::Buffer,
        codes_a: &Self::Buffer,
        scales_a: &Self::Buffer,
        codes_b: &Self::Buffer,
        scales_b: &Self::Buffer,
        _status: &mut VerificationStatus,
    ) -> Result<()> {
        self.packed_linear_pair(out_a, out_b, input, codes_a, scales_a, codes_b, scales_b)
    }
    fn verify_packed_swiglu_linear(
        &self,
        output: &mut Self::Buffer,
        gate: &Self::Buffer,
        up: &Self::Buffer,
        codes: &Self::Buffer,
        scales: &Self::Buffer,
        _status: &mut VerificationStatus,
    ) -> Result<()> {
        self.packed_swiglu_linear(output, gate, up, codes, scales)
    }
    fn verify_packed_swiglu_pair(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        codes_a: &Self::Buffer,
        scales_a: &Self::Buffer,
        codes_b: &Self::Buffer,
        scales_b: &Self::Buffer,
        _status: &mut VerificationStatus,
    ) -> Result<()> {
        self.packed_swiglu_pair(output, input, codes_a, scales_a, codes_b, scales_b)
    }
}
/// Explicit decode-order opt-in. See [`DecodeBatchOps`] for the row error contract.
#[allow(clippy::too_many_arguments)]
pub trait DecodeAttentionOps: InferenceOps {
    fn verify_cross_gqa(
        &self,
        output: &mut Self::Buffer,
        query: &Self::Buffer,
        key: &Self::Buffer,
        value: &Self::Buffer,
        spec: GqaSpec,
        _status: &mut VerificationStatus,
    ) -> Result<()> {
        self.cross_gqa(output, query, key, value, spec)
    }

    fn verify_causal_gqa(
        &self,
        output: &mut Self::Buffer,
        query: &Self::Buffer,
        key: &Self::Buffer,
        value: &Self::Buffer,
        key_cache: &mut Self::Buffer,
        value_cache: &mut Self::Buffer,
        cache_len: &mut u64,
        spec: GqaSpec,
        _status: &mut VerificationStatus,
    ) -> Result<()> {
        self.causal_gqa(
            output,
            query,
            key,
            value,
            key_cache,
            value_cache,
            cache_len,
            spec,
        )
    }
}
/// Explicit decode-order opt-in. See [`DecodeBatchOps`] for the row error contract.
#[allow(clippy::too_many_arguments)]
pub trait DecodeConvOps: InferenceOps {
    fn verify_gated_short_convolution(
        &self,
        output: &mut Self::Buffer,
        projection: &Self::Buffer,
        kernel: &Self::Buffer,
        history: &mut Self::Buffer,
        spec: GatedShortConvSpec,
        _status: &mut VerificationStatus,
    ) -> Result<()> {
        self.gated_short_convolution(output, projection, kernel, history, spec)
    }
}
/// Opt in only after qualifying *all* operations for bit-identical one-token
/// arithmetic at every position in a causal block of one to sixteen inputs.
/// A forwarding default is valid only for invariant arithmetic without eager
/// row failures. Eager backends must instead record numerical errors by token,
/// initialize failed cells with finite scratch values and finish valid rows.
/// Shape, storage, resource and submission errors always fail immediately.
#[allow(clippy::too_many_arguments)]
pub trait DecodeBatchOps:
    DecodeDenseOps + DecodePackedOps + DecodeAttentionOps + DecodeConvOps
{
    fn verify_add(
        &self,
        output: &mut Self::Buffer,
        left: &Self::Buffer,
        right: &Self::Buffer,
        _status: &mut VerificationStatus,
    ) -> Result<()> {
        self.add(output, left, right)
    }
    fn verify_multiply(
        &self,
        output: &mut Self::Buffer,
        left: &Self::Buffer,
        right: &Self::Buffer,
        _status: &mut VerificationStatus,
    ) -> Result<()> {
        self.multiply(output, left, right)
    }
    fn verify_swiglu(
        &self,
        output: &mut Self::Buffer,
        gate: &Self::Buffer,
        up: &Self::Buffer,
        _status: &mut VerificationStatus,
    ) -> Result<()> {
        self.swiglu(output, gate, up)
    }
    fn verify_row_rms_norm(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        weight: &Self::Buffer,
        epsilon: f32,
        _status: &mut VerificationStatus,
    ) -> Result<()> {
        self.row_rms_norm(output, input, weight, epsilon)
    }
    fn verify_add_row_rms_norm(
        &self,
        sum: &mut Self::Buffer,
        normed: &mut Self::Buffer,
        left: &Self::Buffer,
        right: &Self::Buffer,
        weight: &Self::Buffer,
        epsilon: f32,
        _status: &mut VerificationStatus,
    ) -> Result<()> {
        self.add_row_rms_norm(sum, normed, left, right, weight, epsilon)
    }
    fn verify_qk_norm_rope(
        &self,
        query_out: &mut Self::Buffer,
        key_out: &mut Self::Buffer,
        query: &Self::Buffer,
        key: &Self::Buffer,
        query_weight: &Self::Buffer,
        key_weight: &Self::Buffer,
        positions: &[u64],
        rope: RotarySpec,
        key_value_heads: PackedHeadSpec,
        epsilon: f32,
        _status: &mut VerificationStatus,
    ) -> Result<()> {
        self.qk_norm_rope(
            query_out,
            key_out,
            query,
            key,
            query_weight,
            key_weight,
            positions,
            rope,
            key_value_heads,
            epsilon,
        )
    }
    fn verify_head_rms_norm(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        weight: &Self::Buffer,
        heads: PackedHeadSpec,
        epsilon: f32,
        _status: &mut VerificationStatus,
    ) -> Result<()> {
        self.head_rms_norm(output, input, weight, heads, epsilon)
    }
    fn verify_split_half_rotary(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        positions: &[u64],
        spec: RotarySpec,
        _status: &mut VerificationStatus,
    ) -> Result<()> {
        self.split_half_rotary(output, input, positions, spec)
    }
    fn verify_rms_norm_add(
        &self,
        output: &mut Self::Buffer,
        residual: &Self::Buffer,
        input: &Self::Buffer,
        weight: &Self::Buffer,
        epsilon: f32,
        _status: &mut VerificationStatus,
    ) -> Result<()> {
        self.rms_norm_add(output, residual, input, weight, epsilon)
    }
    fn verify_sigmoid_gate_heads(
        &self,
        output: &mut Self::Buffer,
        input: &Self::Buffer,
        gate: &Self::Buffer,
        heads: PackedHeadSpec,
        _status: &mut VerificationStatus,
    ) -> Result<()> {
        self.sigmoid_gate_heads(output, input, gate, heads)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn independent_rows_reject_invalid_indices_without_changing_valid_rows() -> Result<()> {
        let mut status = VerificationStatus::independent(2);
        let first = ExecutorError::BackendFailure("first");
        status.record(0, first.clone())?;
        for index in [2, usize::MAX] {
            assert!(matches!(
                status.record(index, ExecutorError::BackendFailure("invalid")),
                Err(ExecutorError::OutOfBounds(_))
            ));
            assert!(matches!(
                status.check(index),
                Err(ExecutorError::OutOfBounds(_))
            ));
        }
        assert_eq!(status.check(0), Err(first));
        status.check(1)?;
        let mut empty = VerificationStatus::independent(0);
        assert!(matches!(
            empty.record(0, ExecutorError::BackendFailure("invalid")),
            Err(ExecutorError::OutOfBounds(_))
        ));
        assert!(matches!(empty.check(0), Err(ExecutorError::OutOfBounds(_))));
        Ok(())
    }
}
