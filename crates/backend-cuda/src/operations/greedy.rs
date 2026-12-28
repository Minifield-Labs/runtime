//! Fixed launch geometry for a traced one-token append. The device reads
//! changing positions, selectors and cache lengths from the same control block.
use crate::{CudaBackend, CudaBuffer, kernels::Kernel, p, product};
use minifield_engine_api::{
    AllocationClass, DType, ExecutorError, GqaSpec, Result, RotarySpec, Shape,
};
use std::rc::Rc;

fn cache_geometry(
    position: u32,
    offset: u64,
    window: u32,
    capacity: u64,
    width: u64,
) -> Result<()> {
    let expected = if window == 0 {
        position
    } else {
        position.min(window - 1)
    };
    if offset != u64::from(expected) || offset >= capacity {
        return Err(ExecutorError::InvalidShape("CUDA graph KV offset differs"));
    }
    p(product(capacity, width)?)?;
    Ok(())
}

impl CudaBackend {
    pub(super) fn greedy_rotary_table(
        &self,
        positions: &[u64],
        spec: RotarySpec,
    ) -> Result<(Rc<CudaBuffer>, u32)> {
        let capacity = self.graph_capacity()?;
        let position = self.graph_step_position()?;
        if position >= capacity || positions != [u64::from(position)] {
            return Err(ExecutorError::InvalidShape("CUDA graph position differs"));
        }
        let dimension = spec.heads().head_dim();
        let key = (
            f64::from(spec.theta()).to_bits(),
            dimension,
            spec.rotary_dim(),
            capacity,
        );
        let table = self.graph_table(key, || {
            let elements = product(u64::from(capacity), u64::from(dimension))?;
            p(elements)?;
            self.preflight_allocation(
                Shape::new(&[elements])?,
                DType::F32,
                AllocationClass::Scratch,
            )?;
            self.stage_rotary_table(u64::from(capacity), 0..u64::from(capacity), spec)
        })?;
        Ok((table, capacity))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn greedy_attention(
        &self,
        output: &CudaBuffer,
        query: &CudaBuffer,
        key: &CudaBuffer,
        value: &CudaBuffer,
        key_cache: &CudaBuffer,
        value_cache: &CudaBuffer,
        control: &CudaBuffer,
        offset: u64,
        spec: GqaSpec,
    ) -> Result<()> {
        self.graph_require_dense()?;
        let window = spec.window_size().unwrap_or(0);
        let capacity = Self::shape(key_cache).dim(0)?;
        let width = spec.key_value_heads().packed_width()?;
        cache_geometry(self.graph_step_position()?, offset, window, capacity, width)?;
        p(Self::shape(query).element_count()?)?;
        self.device.dispatch(
            Kernel::KvAppend,
            &[key_cache, value_cache, key, value, control],
            &[p(width)?, p(capacity)?, window],
            width,
        )?;

        let heads = spec.query_heads().heads();
        let dimension = spec.query_heads().head_dim();
        let kv_heads = spec.key_value_heads().heads();
        let words = [1, heads, dimension, kv_heads, p(capacity)?, 0, 0, window];
        if let Some((_, group, _)) = Self::flash_attention_admitted(spec) {
            if offset < 255 {
                return self.device.launch(
                    Kernel::GreedyAttentionFlashWarp,
                    &[output, query, key_cache, value_cache, control],
                    &words,
                    [kv_heads, 1, 1],
                    [group * 32, 1, 1],
                    0,
                );
            }
            // The eager split count saturates at eight for all visible lengths >= 256.
            let splits = 8;
            let partial_shape = Shape::new(&[
                u64::from(splits),
                u64::from(heads),
                u64::from(dimension) + 2,
            ])?;
            p(partial_shape.element_count()?)?;
            let partials = self.new_scratch(partial_shape)?;
            self.device.launch(
                Kernel::GreedyAttentionFlashSplitk,
                &[&partials, query, key_cache, value_cache, control],
                &[
                    heads,
                    dimension,
                    kv_heads,
                    0,
                    p(capacity)?,
                    splits,
                    0,
                    window,
                ],
                [kv_heads, splits, 1],
                [group * 32, 1, 1],
                0,
            )?;
            return self.device.launch(
                Kernel::AttentionFlashReduce,
                &[output, &partials],
                &[heads, dimension, kv_heads, 0, 0, splits, 0],
                [heads, 1, 1],
                [32, 1, 1],
                0,
            );
        }
        let rows = u64::from(heads);
        p(product(rows, capacity)?)?;
        let scores = self.new_scratch(Shape::new(&[rows, capacity])?)?;
        self.device.dispatch(
            Kernel::GreedyAttention,
            &[output, query, key_cache, value_cache, &scores, control],
            &words,
            product(rows, 32)?,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::cache_geometry;
    use minifield_engine_api::Result;

    #[test]
    fn greedy_graph_checks_full_and_compacted_cache_extents() -> Result<()> {
        cache_geometry(254, 254, 0, 512, 128)?;
        cache_geometry(255, 255, 256, 256, 128)?;
        cache_geometry(400, 255, 256, 256, 128)?;
        cache_geometry(400, 0, 1, 1, 128)?;
        assert!(cache_geometry(400, 254, 256, 256, 128).is_err());
        assert!(cache_geometry(400, 255, 256, 255, 128).is_err());
        assert!(cache_geometry(0, 0, 0, u64::from(u32::MAX), 2).is_err());
        Ok(())
    }
}
