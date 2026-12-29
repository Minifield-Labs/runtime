use super::*;
use crate::vmm::{CHUNK, GraphKey};
use minifield_engine_api::KvLayout;

#[test]
fn greedy_graph_packed_key_tracks_bindings_not_dynamic_ranges() -> Result<()> {
    let owner = Rc::new(());
    let binding = GraphKey {
        storage: 1,
        layout: KvLayout::new(512, 2, 1, 64)?,
        table: 5,
        physical: CHUNK,
    };
    let sliding = GraphKey {
        storage: 2,
        layout: KvLayout::new(64, 1, 1, 64)?.with_circular(),
        table: 6,
        ..binding
    };
    let key = |position| {
        let step = GreedyStep::new(
            &owner,
            [1; 32],
            [2; 32],
            512,
            position,
            1,
            128,
            Some(32),
            true,
            64,
            2,
        )?;
        Key::new(step, 9, 1, [Some(binding), Some(sliding)])
    };
    let original = key(1)?;
    for n in [2, 30, 31, 32, 63, 64, 254, 255] {
        assert!(original.matches(&key(n.into())?, n, n));
    }
    for index in 0..2 {
        for change in 0..5 {
            let mut other = original.clone();
            let entry = other.packed[index].as_mut().ok_or(OUTSIDE)?;
            match change {
                0 => entry.storage += 1,
                1 => entry.table += 1,
                2 => entry.physical += CHUNK,
                3 => entry.layout = KvLayout::new(512, 3, 1, 64)?,
                _ => other.packed[index] = None,
            }
            assert!(!original.matches(&other, 2, 2));
        }
    }
    assert!(!original.matches(&original, 2, 3));
    let mut other = original.clone();
    other.generation += 1;
    assert!(!original.matches(&other, 2, 2));
    other = original.clone();
    other.owner = Rc::new(());
    assert!(!original.matches(&other, 2, 2));
    Ok(())
}

#[test]
fn greedy_graph_packed_ordinals_require_complete_ordered_pairs() -> Result<()> {
    let mut pairs = Pairs::default();
    assert!(pairs.advance(0, 0, 2, true).is_err());
    assert!(pairs.advance(0, 1, 2, false).is_err());
    for (group, layer, count) in [(0, 0, 2), (1, 0, 1), (0, 1, 2)] {
        assert!(!pairs.complete([2, 1]));
        pairs = pairs.advance(group, layer, count, false)?;
        assert!(pairs.advance(group, layer, count, false).is_err());
        assert!(pairs.advance(1 - group, 0, 2, true).is_err());
        assert!(pairs.advance(group, layer + 1, count, true).is_err());
        pairs = pairs.advance(group, layer, count, true)?;
        assert!(pairs.advance(group, layer, count, false).is_err());
    }
    assert!(pairs.complete([2, 1]));
    assert!(pairs.advance(0, 2, 2, false).is_err());
    Ok(())
}

#[cfg(target_os = "linux")]
mod native {
    use super::*;
    use crate::graph_assets::finish;
    use minifield_engine_api::{
        CompletionPoll, InferenceCompletion, InferenceOps, KvBacking, KvOps, KvOptions,
        KvPrecision, TokenIds,
    };

    const OPTIONS: KvOptions = KvOptions {
        precision: KvPrecision::Int8G64,
        free_vram_reserve_bytes: 0,
    };

    struct Fixture {
        owner: Rc<()>,
        sample: CudaBuffer,
        table: CudaBuffer,
        keys: CudaBuffer,
        values: CudaBuffer,
        query: CudaBuffer,
        out: CudaBuffer,
        slots: [Option<KvSlot>; 2],
        window: Option<u32>,
        dim: u32,
    }

    fn write(slot: &KvSlot, start: u32, layer: u32) -> KvWrite<'_> {
        KvWrite {
            slot,
            layer,
            start,
            rows: 1,
            input_offset: 0,
        }
    }

    fn read(slot: &KvSlot, position: u32, layer: u32, window: Option<u32>) -> KvRead<'_> {
        KvRead {
            slot,
            layer,
            first_visible: window.map_or(0, |w| position.saturating_sub(w - 1)),
            query_start: position,
            rows: 1,
            query_offset: 0,
            output_offset: 0,
        }
    }

    fn seed(gpu: &mut CudaBackend, slot: &KvSlot, rows: u32) -> Result<()> {
        let width = slot.layout().head_dim();
        let shape = Shape::new(&[u64::from(rows), u64::from(width)])?;
        let keys = gpu.allocate_f32(shape)?;
        let mut data = vec![0.; (rows * width) as usize];
        for row in data.chunks_exact_mut(width as usize) {
            row[0] = 127.;
        }
        let values = gpu.upload_f32(shape, &data)?;
        for layer in 0..slot.layout().layers() {
            gpu.kv_append_int8(
                KvWrite {
                    rows,
                    ..write(slot, 0, layer)
                },
                &keys,
                &values,
            )?;
        }
        finish(gpu.fence()?);
        Ok(())
    }

    impl Fixture {
        fn new(
            gpu: &mut CudaBackend,
            dim: u32,
            full: bool,
            window: Option<u32>,
            rows: u32,
        ) -> Result<Self> {
            let mut slots = [None, None];
            if full {
                slots[0] = Some(gpu.reserve_kv(KvLayout::new(260, 2, 1, dim)?, OPTIONS)?);
            }
            if window.is_some() {
                slots[1] =
                    Some(gpu.reserve_kv(KvLayout::new(64, 1, 1, dim)?.with_circular(), OPTIONS)?);
            }
            for slot in slots.iter().flatten() {
                gpu.resize_kv(slot, slot.layout().capacity())?;
                assert_eq!(gpu.kv_stats(slot)?.backing, KvBacking::CudaVmm);
                seed(gpu, slot, rows)?;
            }
            let width = u64::from(dim);
            let mut data = vec![0.; (2 * dim * dim) as usize];
            for (i, row) in data.chunks_exact_mut(dim as usize).enumerate() {
                row[1 + i % 4] = 254.;
            }
            let row = Shape::new(&[1, width])?;
            let grouped = Shape::new(&[1, 2 * width])?;
            Ok(Self {
                owner: Rc::new(()),
                sample: gpu.allocate_f32(Shape::new(&[1])?)?,
                table: gpu.upload_f32(Shape::new(&[2 * width, width])?, &data)?,
                keys: gpu.allocate_f32(row)?,
                values: gpu.allocate_f32(row)?,
                query: gpu.allocate_f32(grouped)?,
                out: gpu.allocate_f32(grouped)?,
                slots,
                window,
                dim,
            })
        }

        fn step(&mut self, gpu: &mut CudaBackend, position: u32) -> Result<GreedyDecision> {
            let step = GreedyStep::new(
                &self.owner,
                [1; 32],
                [2; 32],
                260,
                position.into(),
                position % 4,
                self.dim * 2,
                self.window,
                self.slots[0].is_some(),
                self.dim,
                2,
            )?
            .with_packed_kv(self.slots[0].as_ref(), self.slots[1].as_ref())?;
            gpu.try_greedy_step(step, &mut self.sample, |b, sample| {
                b.gather_rows(&mut self.values, &self.table, TokenIds::Device(sample))?;
                for slot in self.slots.iter().flatten() {
                    let mut spec = GqaSpec::new(2, 1, self.dim)?;
                    if slot.layout().circular() {
                        spec = spec.with_window(self.window.ok_or(OUTSIDE)?)?;
                    }
                    for layer in 0..slot.layout().layers() {
                        let append = write(slot, position, layer);
                        if slot.layout().circular() {
                            b.kv_append_int8_indirect(&[append], &self.keys, &self.values)?;
                        } else {
                            b.kv_append_int8(append, &self.keys, &self.values)?;
                        }
                        b.causal_gqa_int8(
                            &mut self.out,
                            &self.query,
                            read(slot, position, layer, spec.window_size()),
                            spec,
                        )?;
                    }
                }
                b.argmax(sample, &self.out)
            })
        }

        fn extents(&self, gpu: &CudaBackend) -> Result<[u64; 2]> {
            let mut bytes = [0; 2];
            for (i, slot) in self.slots.iter().enumerate() {
                if let Some(slot) = slot {
                    bytes[i] = gpu.kv_stats(slot)?.physical_bytes;
                }
            }
            Ok(bytes)
        }
    }

    #[test]
    #[ignore = "requires native CUDA graphs and VMM"]
    fn greedy_graph_packed_replay_and_replacement() -> Result<()> {
        let backend = hardware::backend()?;
        let gpu = &mut *backend.borrow_mut();
        for (dim, full, window) in [
            (64, true, None),
            (128, false, Some(1)),
            (192, true, Some(4)),
        ] {
            let mut f = Fixture::new(gpu, dim, full, window, 63)?;
            let count = 2 * u64::from(full) + u64::from(window.is_some());
            for position in 63..67 {
                if position == 65 {
                    let entry = f.slots.iter_mut().flatten().next().ok_or(OUTSIDE)?;
                    let new = gpu.reserve_kv(entry.layout(), OPTIONS)?;
                    gpu.resize_kv(&new, entry.layout().capacity())?;
                    let n = position.min(entry.layout().capacity());
                    gpu.copy_kv_range(entry, &new, position - n, n)?;
                    finish(gpu.fence()?);
                    *entry = new;
                }
                let before = gpu.graph_stats();
                let decision = f.step(gpu, position)?;
                let expected = if position % 2 == 1 {
                    GreedyDecision::Recorded
                } else {
                    GreedyDecision::Replayed
                };
                assert_eq!(decision, expected);
                finish(gpu.fence()?);
                let stats = gpu.graph_stats();
                assert_eq!(stats.direct_launches, before.direct_launches);
                assert_eq!(stats.inventory["greedy_kv_append_int8"], count);
                assert_eq!(stats.inventory["greedy_attention_flash_int8"], count);
                assert_eq!(stats.packed_physical_bytes, f.extents(gpu)?);
                let output = finish(gpu.read_f32_async(&f.out)?);
                assert!(output[1 + position as usize % 4] > 0.);
                for slot in f.slots.iter().flatten() {
                    let first = (position + 1).saturating_sub(slot.layout().capacity());
                    slot.validate_history(first, position + 1)?;
                    let mut spec = GqaSpec::new(2, 1, dim)?;
                    if slot.layout().circular() {
                        spec = spec.with_window(window.ok_or(OUTSIDE)?)?;
                    }
                    for layer in 0..slot.layout().layers() {
                        gpu.causal_gqa_int8(
                            &mut f.out,
                            &f.query,
                            read(slot, position, layer, spec.window_size()),
                            spec,
                        )?;
                        let actual = finish(gpu.read_f32_async(&f.out)?);
                        assert!(actual[1 + position as usize % 4] > 0.);
                        if slot.layout().circular() || window.is_none() {
                            assert_eq!(actual, output);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires native CUDA graphs and VMM"]
    fn greedy_graph_packed_branch_protection_and_eager_suffix() -> Result<()> {
        let backend = hardware::backend()?;
        let gpu = &mut *backend.borrow_mut();
        let mut f = Fixture::new(gpu, 64, true, None, 61)?;
        assert_eq!(f.step(gpu, 61)?, GreedyDecision::Recorded);
        finish(gpu.fence()?);
        assert_eq!(f.step(gpu, 62)?, GreedyDecision::Replayed);
        finish(gpu.fence()?);
        let root = f.slots[0].clone().ok_or(OUTSIDE)?;
        // Initialize the cached successor eagerly, without advancing the graph.
        let spec = GqaSpec::new(2, 1, 64)?;
        for layer in 0..2 {
            gpu.kv_append_int8(write(&root, 63, layer), &f.keys, &f.values)?;
        }
        gpu.causal_gqa_int8(&mut f.out, &f.query, read(&root, 63, 1, None), spec)?;
        let expected = finish(gpu.read_f32_async(&f.out)?);
        let child = gpu.reserve_branch(&root, 64, OPTIONS)?;
        gpu.resize_kv(&child, 65)?;
        gpu.copy_range(&root, &child, 0, 64)?;
        let before = gpu.graph_stats();
        root.validate_history(0, 63)?;
        assert!(gpu.graph_binding(&root, 0, 63).is_err());
        assert!(f.step(gpu, 63).is_err());
        assert_eq!(gpu.graph_stats(), before);
        assert!(gpu.device.batch_kv.borrow().is_empty());
        f.slots[0] = Some(child);
        assert_eq!(f.step(gpu, 64)?, GreedyDecision::Declined);
        assert_eq!(gpu.graph_stats(), before);
        let child = f.slots[0].take().ok_or(OUTSIDE)?;
        gpu.causal_gqa_int8(&mut f.out, &f.query, read(&child, 63, 1, None), spec)?;
        assert_eq!(finish(gpu.read_f32_async(&f.out)?), expected);
        // Append the same eager row to both writable tails.
        let mut append = |slot: &KvSlot| -> Result<Vec<f32>> {
            assert_eq!(slot.protected_rows(), 64);
            for layer in 0..2 {
                gpu.kv_append_int8(write(slot, 64, layer), &f.keys, &f.values)?;
            }
            gpu.causal_gqa_int8(&mut f.out, &f.query, read(slot, 64, 1, None), spec)?;
            Ok(finish(gpu.read_f32_async(&f.out)?))
        };
        assert_eq!(append(&child)?, append(&root)?);
        drop(child);
        assert_eq!(root.protected_rows(), 0);
        gpu.graph_binding(&root, 0, 63)?.ok_or(OUTSIDE)?;
        f.slots[0] = Some(root);
        assert_eq!(f.step(gpu, 63)?, GreedyDecision::Replayed);
        finish(gpu.fence()?);
        assert_eq!(f.step(gpu, 64)?, GreedyDecision::Replayed);
        finish(gpu.fence()?);
        Ok(())
    }

    #[test]
    #[ignore = "requires native CUDA graphs and VMM"]
    fn greedy_graph_packed_private_suffix_replay_and_trim() -> Result<()> {
        let backend = hardware::backend()?;
        let gpu = &mut *backend.borrow_mut();
        let idle = gpu.resource_report().cache_bytes;
        let mut f = Fixture::new(gpu, 64, true, None, 126)?;
        let root = f.slots[0].take().ok_or(OUTSIDE)?;
        let child = gpu.reserve_branch(&root, 126, OPTIONS)?;
        gpu.resize_kv(&child, 129)?;
        gpu.copy_range(&root, &child, 0, 126)?;
        finish(gpu.fence()?);
        f.slots[0] = Some(child.clone());
        assert_eq!(f.step(gpu, 126)?, GreedyDecision::Recorded);
        finish(gpu.fence()?);
        assert_eq!(gpu.graph_stats().packed_physical_bytes, [2 * CHUNK, 0]);

        // The next cached position becomes immutable after a nested share.
        for layer in 0..2 {
            gpu.kv_append_int8(write(&child, 127, layer), &f.keys, &f.values)?;
        }
        finish(gpu.fence()?);
        let grandchild = gpu.reserve_branch(&child, 128, OPTIONS)?;
        gpu.copy_range(&child, &grandchild, 0, 128)?;
        let before = gpu.graph_stats();
        assert!(f.step(gpu, 127).is_err());
        assert_eq!(gpu.graph_stats(), before);
        grandchild.validate_history(0, 128)?;
        drop(grandchild);

        assert_eq!(f.step(gpu, 127)?, GreedyDecision::Replayed);
        let pending = gpu.fence()?;
        gpu.device.graphs.fault.set(Fault::HoldEvent);
        let held = gpu.resource_report().cache_bytes;
        gpu.resize_kv(&child, 0)?;
        f.slots[0] = None;
        drop(child);
        assert_eq!(gpu.resource_report().cache_bytes, held);
        assert_eq!(root.protected_rows(), 64);
        assert!(gpu.graph_binding(&root, 0, 63).is_err());
        gpu.device.graphs.fault.set(Fault::None);
        finish(pending);
        assert_eq!(root.protected_rows(), 0);
        let output = finish(gpu.read_f32_async(&f.out)?);
        assert!(output[0] > 0. && output[4] > 0.);
        drop((root, f));
        assert_eq!(gpu.resource_report().cache_bytes, idle);
        Ok(())
    }

    #[test]
    #[ignore = "requires native CUDA graphs and VMM"]
    fn greedy_graph_packed_grow_across_window_transition() -> Result<()> {
        let backend = hardware::backend()?;
        let gpu = &mut *backend.borrow_mut();
        let mut f = Fixture::new(gpu, 64, true, Some(4), 2)?;
        for (position, expected_value) in (2..6).zip([254. / 3., 254. / 4., 127. / 4., 0.]) {
            for slot in f.slots.iter().flatten() {
                gpu.resize_kv(slot, position + 1)?;
            }
            let expected = if position == 2 {
                GreedyDecision::Recorded
            } else {
                GreedyDecision::Replayed
            };
            assert_eq!(f.step(gpu, position)?, expected);
            finish(gpu.fence()?);
            let actual = finish(gpu.read_f32_async(&f.out)?);
            // With zero queries each visible value is equally weighted. At
            // position 5 both seeded rows have left the four-token window.
            assert!((actual[0] - expected_value).abs() < 1e-4);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires native CUDA graphs and VMM"]
    fn greedy_graph_packed_decline_rejection_and_revoked_history() -> Result<()> {
        let backend = hardware::backend()?;
        let gpu = &mut *backend.borrow_mut();
        let mut f = Fixture::new(gpu, 64, true, Some(4), 63)?;
        let slot = f.slots[0].as_ref().ok_or(OUTSIDE)?.clone();
        let fixed = gpu.reserve_static_kv(slot.layout(), OPTIONS)?;
        gpu.resize_kv(&fixed, 65)?;
        seed(gpu, &fixed, 63)?;
        f.slots[0] = Some(fixed.clone());
        let before = gpu.graph_stats();
        assert_eq!(f.step(gpu, 63)?, GreedyDecision::Declined);
        assert_eq!(gpu.graph_stats(), before);
        assert!(gpu.device.batch_kv.borrow().is_empty());
        gpu.kv_append_int8(write(&fixed, 63, 0), &f.keys, &f.values)?;
        finish(gpu.fence()?);
        f.slots[0] = Some(slot.clone());
        let busy = gpu.fence()?;
        gpu.device.graphs.fault.set(Fault::HoldEvent);
        let before = gpu.graph_stats();
        assert!(matches!(f.step(gpu, 63)?, GreedyDecision::Rejected(_)));
        assert_eq!(gpu.graph_stats(), before);
        assert!(gpu.device.batch_kv.borrow().is_empty());
        gpu.device.graphs.fault.set(Fault::None);
        finish(busy);
        assert_eq!(f.step(gpu, 63)?, GreedyDecision::Recorded);
        finish(gpu.fence()?);
        let before = gpu.graph_stats();
        gpu.resize_kv(&slot, 1)?;
        assert!(f.step(gpu, 64).is_err());
        gpu.resize_kv(&slot, 65)?;
        assert!(f.step(gpu, 64).is_err());
        let foreign = hardware::backend()?;
        let other = foreign.borrow().reserve_kv(slot.layout(), OPTIONS)?;
        foreign.borrow().resize_kv(&other, 65)?;
        seed(&mut foreign.borrow_mut(), &other, 64)?;
        f.slots[0] = Some(other);
        assert!(f.step(gpu, 64).is_err());
        assert_eq!(gpu.graph_stats(), before);
        gpu.advance_generation()?;
        let mut next = Fixture::new(gpu, 64, true, Some(4), 63)?;
        next.slots[1] = f.slots[1].take();
        assert!(next.step(gpu, 63).is_err());
        next.dim = 128;
        assert!(next.step(gpu, 63).is_err());
        assert_eq!(gpu.graph_stats().launches, before.launches);
        Ok(())
    }

    #[test]
    #[ignore = "requires native CUDA graphs and VMM"]
    #[allow(clippy::too_many_lines)]
    fn greedy_graph_packed_invalid_traces_do_not_commit() -> Result<()> {
        let backend = hardware::backend()?;
        let gpu = &mut *backend.borrow_mut();
        let mut f = Fixture::new(gpu, 64, true, None, 2)?;
        let slot = f.slots[0].as_ref().ok_or(OUTSIDE)?;
        let other = gpu.reserve_kv(slot.layout(), OPTIONS)?;
        gpu.resize_kv(&other, 4)?;
        let shape = Shape::new(&[2, 64])?;
        let keys = gpu.allocate_f32(shape)?;
        let values = gpu.allocate_f32(shape)?;
        let mut k = gpu.allocate_f32(Shape::new(&[260, 64])?)?;
        let mut v = gpu.allocate_f32(Shape::new(&[260, 64])?)?;
        let query = gpu.allocate_f32(Shape::new(&[2, 128])?)?;
        let mut output = gpu.allocate_f32(Shape::new(&[2, 128])?)?;
        let step = GreedyStep::new(
            &f.owner, [1; 32], [2; 32], 260, 2, 0, 128, None, true, 64, 2,
        )?
        .with_packed_kv(Some(slot), None)?;
        let before = gpu.graph_stats();
        for case in 0..18 {
            let mut reached = false;
            let result = gpu.try_greedy_step(step, &mut f.sample, |b, sample| {
                b.gather_rows(&mut f.values, &f.table, TokenIds::Device(sample))?;
                let append = write(slot, 2, 0);
                let pending = read(slot, 2, 0, None);
                let spec = GqaSpec::new(2, 1, 64)?;
                if case >= 8 {
                    b.kv_append_int8(append, &keys, &values)?;
                }
                reached = true;
                let attempt = match case {
                    0 => b.reserve_kv(slot.layout(), OPTIONS).map(drop),
                    1 => b.resize_kv(slot, 4),
                    2 => b.copy_kv_range(slot, &other, 0, 2),
                    3 => b.kv_append_int8(write(&other, 2, 0), &keys, &values),
                    4 => b.kv_append_int8(write(slot, 2, 1), &keys, &values),
                    5 => b.kv_append_int8(KvWrite { rows: 2, ..append }, &keys, &values),
                    6 => b.kv_append_int8(
                        KvWrite {
                            input_offset: 1,
                            ..append
                        },
                        &keys,
                        &values,
                    ),
                    7 => b.kv_append_int8_indirect(&[append, write(slot, 2, 1)], &keys, &values),
                    8 => b.kv_append_int8(append, &keys, &values),
                    9 => b.causal_gqa_int8(
                        &mut f.out,
                        &f.query,
                        KvRead {
                            layer: 1,
                            ..pending
                        },
                        spec,
                    ),
                    10 => b.causal_gqa_int8(&mut f.out, &f.query, pending, spec.with_window(4)?),
                    11 => b.causal_gqa_int8(
                        &mut f.out,
                        &f.query,
                        KvRead {
                            query_start: 1,
                            ..pending
                        },
                        spec,
                    ),
                    12 => b.causal_gqa_int8(
                        &mut output,
                        &query,
                        KvRead {
                            query_offset: 1,
                            ..pending
                        },
                        spec,
                    ),
                    13 => b.causal_gqa_int8(
                        &mut output,
                        &query,
                        KvRead {
                            output_offset: 1,
                            ..pending
                        },
                        spec,
                    ),
                    14 => {
                        b.causal_gqa_int8(&mut f.values, &f.keys, pending, GqaSpec::new(1, 1, 64)?)
                    }
                    15 => b.causal_gqa(
                        &mut f.out, &f.query, &f.keys, &f.values, &mut k, &mut v, &mut 2, spec,
                    ),
                    16 => return b.argmax(sample, &f.out),
                    _ => {
                        b.causal_gqa_int8(&mut f.out, &f.query, pending, spec)?;
                        return b.argmax(sample, &f.out);
                    }
                };
                assert!(attempt.is_err(), "accepted invalid operation {case}");
                attempt
            });
            assert!(reached && result.is_err(), "invalid trace {case}");
            assert_eq!(gpu.graph_stats(), before);
            assert!(gpu.device.batch_kv.borrow().is_empty());
            assert!(gpu.graph_control().is_none());
            assert!(slot.validate_history(2, 3).is_err());
            assert!(
                read(slot, 2, 0, None)
                    .validate(
                        Shape::new(&[1, 128])?,
                        Shape::new(&[1, 128])?,
                        GqaSpec::new(2, 1, 64)?
                    )
                    .is_err()
            );
        }
        assert_eq!(f.step(gpu, 2)?, GreedyDecision::Recorded);
        finish(gpu.fence()?);
        Ok(())
    }

    #[test]
    #[ignore = "requires native CUDA graphs and VMM"]
    fn greedy_graph_packed_pins_survive_trim_drop_and_quarantine() -> Result<()> {
        let backend = hardware::backend()?;
        let gpu = &mut *backend.borrow_mut();
        for hit in [false, true] {
            for fault in [Fault::None, Fault::Upload, Fault::Launch] {
                // A failed capture must not publish its two mapped extents.
                // Seed a distinct successful launch before each such attempt.
                if !hit && fault != Fault::None {
                    let mut prior = Fixture::new(gpu, 64, true, None, 63)?;
                    assert_eq!(prior.step(gpu, 63)?, GreedyDecision::Recorded);
                    finish(gpu.fence()?);
                    let mapped = prior.extents(gpu)?;
                    assert_eq!(mapped, [2 << 20, 0]);
                    assert_eq!(gpu.graph_stats().packed_physical_bytes, mapped);
                }
                let idle = gpu.resource_report();
                let mut f = Fixture::new(gpu, 64, true, Some(4), 64)?;
                if hit {
                    f.step(gpu, 63)?;
                    finish(gpu.fence()?);
                }
                let root = f.slots[0].as_ref().ok_or(OUTSIDE)?;
                let sibling = gpu.reserve_branch(root, 64, OPTIONS)?;
                gpu.copy_range(root, &sibling, 0, 64)?;
                let before = gpu.graph_stats();
                let cache = gpu.resource_report().cache_bytes;
                let extents = f.extents(gpu)?;
                assert_eq!(extents, [2 << 20; 2]);
                if !hit && fault != Fault::None {
                    assert_ne!(extents, before.packed_physical_bytes);
                }
                gpu.device.graphs.fault.set(fault);
                let result = f.step(gpu, 64);
                sibling.validate_history(0, 64)?;
                assert_eq!(result.is_err(), fault != Fault::None);
                let stats = gpu.graph_stats();
                if fault != Fault::None {
                    assert_eq!(stats.hits, before.hits);
                    assert_eq!(stats.launches, before.launches);
                    assert_eq!(stats.packed_physical_bytes, before.packed_physical_bytes);
                }
                assert_eq!(stats.direct_launches, before.direct_launches);
                let mut fence = gpu.fence()?;
                gpu.device.graphs.fault.set(Fault::HoldEvent);
                for slot in f.slots.iter().flatten() {
                    let bytes = gpu.kv_stats(slot)?.table_bytes;
                    assert!(bytes > 0);
                    gpu.resize_kv(slot, 0)?;
                    assert_eq!(gpu.kv_stats(slot)?.table_bytes, bytes);
                }
                assert_eq!(f.extents(gpu)?, extents);
                drop(f);
                if fault != Fault::None {
                    gpu.device.graphs.fault.set(Fault::Query);
                    assert!(matches!(fence.poll_step(), CompletionPoll::Ready(Err(_))));
                }
                let held = gpu.resource_report();
                assert_eq!(held.cache_bytes, cache);
                assert_eq!(
                    held.pending_operation_bytes,
                    idle.pending_operation_bytes + 12
                );
                assert_eq!(gpu.graph_stats().live_executables, 1);
                gpu.device.graphs.fault.set(Fault::None);
                if fault == Fault::None {
                    finish(fence);
                } else {
                    finish(gpu.fence()?);
                }
                sibling.validate_history(0, 64)?;
                drop(sibling);
                let retired = gpu.resource_report();
                assert_eq!(retired.cache_bytes, idle.cache_bytes);
                assert_eq!(
                    retired.pending_operation_bytes,
                    idle.pending_operation_bytes
                );
                assert_eq!(gpu.graph_stats().live_executables, 0);
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires native CUDA graphs and VMM"]
    fn greedy_graph_packed_uncertain_wrap_invalidates_aliases() -> Result<()> {
        let backend = hardware::backend()?;
        let gpu = &mut *backend.borrow_mut();
        for hit in [false, true] {
            for fault in [Fault::Upload, Fault::Launch] {
                let mut f = Fixture::new(gpu, 64, true, Some(4), 64)?;
                if hit {
                    f.step(gpu, 63)?;
                    finish(gpu.fence()?);
                }
                let aliases = f.slots.clone();
                let root = aliases[0].as_ref().ok_or(OUTSIDE)?;
                let sibling = gpu.reserve_branch(root, 64, OPTIONS)?;
                gpu.copy_range(root, &sibling, 0, 64)?;
                let held = gpu.resource_report().cache_bytes;
                for slot in aliases.iter().flatten() {
                    slot.validate_history(0, 64)?;
                }
                gpu.device.graphs.fault.set(fault);
                assert!(f.step(gpu, 64).is_err());
                let check = || {
                    for slot in aliases.iter().flatten() {
                        assert_eq!(slot.backed_rows(), slot.layout().capacity());
                        assert_eq!(slot.validate_history(0, 1).is_ok(), fault == Fault::Upload);
                        assert!(slot.validate_history(64, 65).is_err());
                    }
                };
                check();
                sibling.validate_history(0, 64)?;
                assert_eq!(gpu.resource_report().cache_bytes, held);
                finish(gpu.fence()?);
                check();
                sibling.validate_history(0, 64)?;
                gpu.causal_gqa_int8(
                    &mut f.out,
                    &f.query,
                    read(&sibling, 63, 0, None),
                    GqaSpec::new(2, 1, 64)?,
                )?;
                let output = finish(gpu.read_f32_async(&f.out)?);
                assert!(output[0] > 0.);
                drop(sibling);
                assert_eq!(gpu.graph_stats().live_executables, 0);
                if fault == Fault::Launch {
                    assert!(f.step(gpu, 64).is_err());
                    for slot in aliases.iter().flatten() {
                        seed(gpu, slot, 64)?;
                    }
                }
                assert_eq!(f.step(gpu, 64)?, GreedyDecision::Recorded);
                finish(gpu.fence()?);
            }
        }
        Ok(())
    }
}
