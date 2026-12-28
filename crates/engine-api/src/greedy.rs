//! Bounded replay of one unmasked greedy append to an exclusive prefix.

use std::rc::Rc;

use crate::{ExecutorError, KvSlot, Result, TokenId};

/// Outcome of [`crate::InferenceOps::try_greedy_step`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum GreedyDecision {
    /// Admission failed before recording or enqueueing any work. Propagate
    /// the error without a fallback or a retirement fence.
    Rejected(ExecutorError),
    /// No callback or side effects. Record the ordinary append instead.
    Declined,
    /// Recorded once and submitted the first execution. Metadata already advanced.
    Recorded,
    /// Submitted the same work without recording. Advance host metadata once.
    Replayed,
}

/// Checked controls for a batch of one, consuming one confirmed greedy ID.
/// The model owner and both digests bind the immutable configuration and assets.
/// The sampled buffer supplied alongside this descriptor identifies the exclusive
/// cache and output allocation set. Neither identity alone suffices for reuse.
#[derive(Clone, Copy, Debug)]
pub struct GreedyStep<'a> {
    owner: &'a Rc<()>,
    config_sha256: [u8; 32],
    asset_sha256: [u8; 32],
    capacity: u64,
    position: u64,
    token: TokenId,
    vocab_size: u32,
    window_size: Option<u32>,
    has_full_attention: bool,
    head_dim: u32,
    group_size: u32,
    packed_full: Option<&'a KvSlot>,
    packed_sliding: Option<&'a KvSlot>,
}

impl<'a> GreedyStep<'a> {
    /// Construct from the validated model and the pre-append prefix. The window
    /// is present only for models with sliding layers. Convolution-only models
    /// supply zero for both attention dimensions.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        owner: &'a Rc<()>,
        config_sha256: [u8; 32],
        asset_sha256: [u8; 32],
        capacity: u64,
        position: u64,
        token: TokenId,
        vocab_size: u32,
        window_size: Option<u32>,
        has_full_attention: bool,
        head_dim: u32,
        group_size: u32,
    ) -> Result<Self> {
        if position == 0 || position >= capacity || token >= vocab_size {
            return Err(ExecutorError::OutOfBounds(
                "invalid greedy position or token",
            ));
        }
        let attention = has_full_attention || window_size.is_some();
        if window_size == Some(0) || (head_dim != 0) != attention || (group_size != 0) != attention
        {
            return Err(ExecutorError::InvalidShape(
                "invalid greedy attention geometry",
            ));
        }
        Ok(Self {
            owner,
            config_sha256,
            asset_sha256,
            capacity,
            position,
            token,
            vocab_size,
            window_size,
            has_full_attention,
            head_dim,
            group_size,
            packed_full: None,
            packed_sliding: None,
        })
    }

    /// Lend the pre-grown packed slots for exactly the declared attention groups.
    /// The backend must check ownership and visible history on every submission,
    /// including replay. The executor retains the exclusive append reservation.
    pub fn with_packed_kv(
        mut self,
        full: Option<&'a KvSlot>,
        sliding: Option<&'a KvSlot>,
    ) -> Result<Self> {
        if (full.is_none() && sliding.is_none())
            || full.is_some() != self.has_full_attention
            || sliding.is_some() != self.window_size.is_some()
        {
            return Err(ExecutorError::InvalidArgument(
                "packed slots do not match attention groups",
            ));
        }
        let next = u32::try_from(self.position)
            .ok()
            .and_then(|position| position.checked_add(1))
            .ok_or(ExecutorError::Overflow("packed KV position exceeds u32"))?;
        if let (Some(full), Some(sliding)) = (full, sliding)
            && full.layout().kv_heads() != sliding.layout().kv_heads()
        {
            return Err(ExecutorError::InvalidShape("inconsistent packed KV heads"));
        }
        for (slot, window) in [(full, None), (sliding, self.window_size)] {
            let Some(slot) = slot else { continue };
            let layout = slot.layout();
            let capacity = u64::from(layout.capacity());
            if layout.head_dim() != self.head_dim
                || layout.circular() != window.is_some()
                || match window {
                    None => capacity != self.capacity,
                    Some(size) => capacity < self.capacity.min(u64::from(size)),
                }
            {
                return Err(ExecutorError::InvalidShape("invalid packed KV layout"));
            }
            if slot.backed_rows() < next.min(layout.capacity()) {
                return Err(ExecutorError::OutOfBounds("unbacked packed KV append"));
            }
        }
        self.packed_full = full;
        self.packed_sliding = sliding;
        Ok(self)
    }

    /// Full-attention packed storage, absent for dense or convolution-only steps.
    #[must_use]
    pub fn packed_full(&self) -> Option<&'a KvSlot> {
        self.packed_full
    }

    /// Circular packed storage for sliding layers, if supplied.
    #[must_use]
    pub fn packed_sliding(&self) -> Option<&'a KvSlot> {
        self.packed_sliding
    }

    /// Compare by allocation identity, not value.
    #[must_use]
    pub fn owner(&self) -> &'a Rc<()> {
        self.owner
    }
    #[must_use]
    pub fn config_sha256(&self) -> [u8; 32] {
        self.config_sha256
    }
    #[must_use]
    pub fn asset_sha256(&self) -> [u8; 32] {
        self.asset_sha256
    }
    #[must_use]
    pub fn capacity(&self) -> u64 {
        self.capacity
    }
    #[must_use]
    pub fn position(&self) -> u64 {
        self.position
    }
    /// Logical pre-append length, before any layer-local sliding compaction.
    #[must_use]
    pub fn kv_len(&self) -> u64 {
        self.position
    }
    #[must_use]
    pub fn token(&self) -> TokenId {
        self.token
    }
    #[must_use]
    pub fn vocab_size(&self) -> u32 {
        self.vocab_size
    }
    #[must_use]
    pub fn window_size(&self) -> Option<u32> {
        self.window_size
    }
    #[must_use]
    pub fn has_full_attention(&self) -> bool {
        self.has_full_attention
    }
    #[must_use]
    pub fn head_dim(&self) -> u32 {
        self.head_dim
    }
    #[must_use]
    pub fn group_size(&self) -> u32 {
        self.group_size
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_graph_rejects_invalid_controls_before_recording() {
        let owner = Rc::new(());
        let step = |position, token, window| {
            GreedyStep::new(
                &owner,
                [0; 32],
                [1; 32],
                u64::MAX,
                position,
                token,
                8,
                Some(window),
                true,
                32,
                2,
            )
        };
        assert!(step(u64::MAX - 1, 7, 1).is_ok());
        assert!(step(u64::MAX, 7, 1).is_err());
        assert!(step(0, 7, 1).is_err());
        assert!(step(1, 8, 1).is_err());
        assert!(step(1, 7, 0).is_err());
    }
}
