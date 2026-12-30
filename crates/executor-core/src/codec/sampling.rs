//! Token and per-book sampling share a single staged random stream.

use minifield_engine_api::{ExecutorError, Result};
use std::{cmp::Ordering, collections::HashSet};

/// Sampling controls for one generation request. A missing seed continues the session stream.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    /// Zero selects the first maximum without consuming any random draws.
    pub temperature: f32,
    /// Zero retains the full vocabulary.
    pub top_k: usize,
    pub rep_penalty: f32,
    pub rep_window: usize,
    /// Applied by the session only when starting the request, never by an individual draw.
    pub seed: Option<u64>,
}

impl Default for Sampling {
    fn default() -> Self {
        Self {
            temperature: 0.,
            top_k: 0,
            rep_penalty: 1.,
            rep_window: 0,
            seed: None,
        }
    }
}

impl Sampling {
    /// Validate the policy against a token vocabulary and request context before generation.
    pub fn validate(&self, vocab: usize, max_tokens: u64) -> Result<()> {
        if self.rep_window as u64 > max_tokens {
            return Err(ExecutorError::InvalidArgument(
                "repetition window exceeds the session context",
            ));
        }
        self.validate_distribution(vocab)
    }

    pub(super) fn validate_distribution(&self, vocab: usize) -> Result<()> {
        if !self.temperature.is_finite() || self.temperature < 0. {
            return Err(ExecutorError::InvalidArgument(
                "temperature must be finite and nonnegative",
            ));
        }
        if !self.rep_penalty.is_finite() || self.rep_penalty <= 0. {
            return Err(ExecutorError::InvalidArgument(
                "repetition penalty must be finite and positive",
            ));
        }
        if vocab == 0 || self.top_k > vocab {
            return Err(ExecutorError::InvalidArgument(
                "invalid vocabulary or top_k",
            ));
        }
        Ok(())
    }

    /// Sample one score row with chronological history for a single vocabulary.
    /// Call [`Self::validate`] for the request limits and apply the seed to `rng`
    /// once at request start. This operation never reseeds or modifies the scores.
    pub fn sample(
        &self,
        logits: &[f32],
        history: impl DoubleEndedIterator<Item = u32>,
        rng: &mut u64,
    ) -> Result<u32> {
        if logits.is_empty() {
            return Err(ExecutorError::InvalidShape(
                "cannot sample an empty vocabulary",
            ));
        }
        self.validate_distribution(logits.len())?;
        if u32::try_from(logits.len()).is_err() {
            return Err(ExecutorError::InvalidShape(
                "vocabulary exceeds token ID range",
            ));
        }
        let mut recent = HashSet::new();
        if self.rep_window != 0 && self.rep_penalty.total_cmp(&1.).is_ne() {
            recent.extend(history.rev().take(self.rep_window));
        }
        let penalty = f64::from(self.rep_penalty);
        let stochastic = self.temperature > 0.;
        let need_masses = stochastic && self.top_k != 1;
        let mut candidates = Vec::with_capacity(if need_masses { logits.len() } else { 0 });
        let mut best = (0, f64::NEG_INFINITY);
        for (id, &score) in (0_u32..).zip(logits) {
            if !score.is_finite() {
                return Err(ExecutorError::InvalidArgument("nonfinite sampling score"));
            }
            let mut value = f64::from(score);
            if !recent.is_empty() && recent.contains(&id) {
                value = if value > 0. {
                    value / penalty
                } else {
                    value * penalty
                };
            }
            if value > best.1 {
                best = (id, value);
            }
            if need_masses {
                candidates.push((id, value));
            }
        }
        if !stochastic {
            return Ok(best.0);
        }
        if self.top_k == 1 {
            // One draw per stochastic sample, even for a distribution with only one entry.
            splitmix64(rng);
            return Ok(best.0);
        }
        if self.top_k != 0 && self.top_k < candidates.len() {
            candidates.select_nth_unstable_by(self.top_k - 1, |&(i, a), &(j, b)| {
                if a > b {
                    Ordering::Less
                } else if a < b {
                    Ordering::Greater
                } else {
                    i.cmp(&j)
                }
            });
            candidates.truncate(self.top_k);
            // Keep the categorical intervals in vocabulary order, independent of partitioning.
            candidates.sort_unstable_by_key(|&(id, _)| id);
        }
        let mut sum = 0.;
        for (_, value) in &mut candidates {
            *value = ((*value - best.1) / f64::from(self.temperature)).exp();
            sum += *value;
        }
        categorical(candidates, sum, rng)
    }
}

pub(super) fn categorical(
    candidates: impl IntoIterator<Item = (u32, f64)>,
    sum: f64,
    rng: &mut u64,
) -> Result<u32> {
    if !sum.is_finite() || sum <= 0. {
        return Err(ExecutorError::InvalidArgument(
            "invalid sampling probabilities",
        ));
    }
    let target = uniform(rng) * sum;
    let mut cumulative = 0.;
    for (id, mass) in candidates {
        cumulative += mass;
        if cumulative > target {
            return Ok(id);
        }
    }
    Err(ExecutorError::InvalidArgument("invalid sampling interval"))
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[allow(clippy::cast_possible_truncation)] // Only the high 24 bits remain.
fn uniform(state: &mut u64) -> f64 {
    f64::from((splitmix64(state) >> 40) as u32) / 16_777_216.
}

#[allow(clippy::cast_possible_truncation)] // Reduce in u64 before narrowing, including on wasm32.
pub(super) fn shuffle(order: &mut [usize], state: &mut u64) {
    for i in (1..order.len()).rev() {
        let j = (splitmix64(state) % (i + 1) as u64) as usize;
        order.swap(i, j);
    }
}
