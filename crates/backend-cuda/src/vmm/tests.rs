use super::*;

#[test]
fn chunk_rounding_and_granularity() -> Result<()> {
    assert_eq!(rounded(0)?, 0);
    assert_eq!(rounded(CHUNK - 1)?, CHUNK);
    assert_eq!(rounded(CHUNK)?, CHUNK);
    assert_eq!(rounded(CHUNK + 1)?, 2 * CHUNK);
    assert!(rounded(u64::MAX).is_err());
    for granularity in [0, 3, CHUNK * 2] {
        assert!(!compatible(granularity));
    }
    assert!(compatible(CHUNK));
    assert!(compatible(65536));
    Ok(())
}

#[test]
fn headroom_includes_tables_without_overflow() {
    assert!(admit(110, 40, 10, 60).is_ok());
    assert!(admit(109, 40, 10, 60).is_err());
    assert!(admit(u64::MAX, 1, 0, u64::MAX).is_err());
    assert!(admit(u64::MAX, u64::MAX, 1, 0).is_err());
}

#[cfg(target_os = "linux")]
mod hardware {
    use super::*;
    use minifield_engine_api::{KvPrecision, ResourceLimits};
    use std::sync::{
        OnceLock,
        mpsc::{Receiver, Sender, channel},
    };

    const LIMITS: ResourceLimits = ResourceLimits {
        max_total_bytes: 512 << 20,
        max_allocation_bytes: 16 << 20,
        max_pending_operations: 16,
    };
    const OPTIONS: KvOptions = KvOptions {
        precision: KvPrecision::Int8G64,
        free_vram_reserve_bytes: 0,
    };

    fn layout() -> Result<KvLayout> {
        KvLayout::new(256, 8, 8, 128)
    }

    fn cache(backend: &CudaBackend) -> u64 {
        backend.device.accounting.borrow().report.cache_bytes
    }

    fn touch(backend: &CudaBackend, slot: &KvSlot, offset: u64, value: Option<u8>) -> Result<u8> {
        backend
            .kv_storage(slot)?
            .state
            .borrow()
            .local
            .as_ref()
            .ok_or(ExecutorError::WrongBackend)?
            .borrow()
            .memory
            .probe(offset, value)
    }

    #[test]
    #[ignore = "requires isolated CUDA VMM hardware"]
    fn elastic_slots_and_static_release() -> Result<()> {
        let backend = CudaBackend::new(1, LIMITS)?;
        let layout = layout()?;
        for kind in [KvBacking::CudaVmm, KvBacking::CudaStatic] {
            let reserve = || {
                if kind == KvBacking::CudaStatic {
                    backend.reserve_static_kv(layout, OPTIONS)
                } else {
                    backend.reserve_kv(layout, OPTIONS)
                }
            };
            for cycle in 0..3 {
                let before = backend.memory_info()?.0;
                let mut slots = (0..64).map(|_| reserve()).collect::<Result<Vec<_>>>()?;
                assert_eq!(cache(&backend), 0);
                for slot in &slots {
                    let stats = backend.kv_stats(slot)?;
                    assert_eq!(stats.backing, kind);
                    assert_eq!(stats.physical_bytes + stats.table_bytes, 0);
                }
                let mut expected = 0;
                for pass in [0, 1, 2, 1, 0, 2] {
                    for (index, slot) in (0_u8..).zip(&slots) {
                        let rows = 1 + ((u32::from(index) + pass) % 3) * 64;
                        let old = backend.kv_stats(slot)?;
                        expected -= old.physical_bytes + old.table_bytes;
                        backend.resize_kv(slot, rows)?;
                        let stats = backend.kv_stats(slot)?;
                        let payload = layout.bytes_for_rows(rows)?;
                        let physical = if kind == KvBacking::CudaVmm {
                            rounded(payload)?
                        } else {
                            layout.capacity_bytes()
                        };
                        assert_eq!(stats.physical_bytes, physical);
                        assert_eq!(
                            stats.table_bytes,
                            8 * (physical / layout.page_bytes()).min(4)
                        );
                        expected += physical + stats.table_bytes;
                        assert_eq!(cache(&backend), expected);
                        if old.backed_rows > 0 {
                            assert_eq!(touch(&backend, slot, 0, None)?, index);
                        }
                        assert_eq!(touch(&backend, slot, 0, Some(index))?, index);
                        assert_eq!(touch(&backend, slot, payload - 1, Some(!index))?, !index);
                    }
                }
                let peak = backend.memory_info()?.0;
                while !slots.is_empty() {
                    let slot = slots.swap_remove(slots.len() / 3);
                    let stats = backend.kv_stats(&slot)?;
                    expected -= stats.physical_bytes + stats.table_bytes;
                    if slots.len().is_multiple_of(2) {
                        backend.resize_kv(&slot, 0)?;
                        assert_eq!(cache(&backend), expected);
                    }
                    drop(slot);
                    assert_eq!(cache(&backend), expected);
                }
                let after = backend.memory_info()?.0;
                eprintln!(
                    "{kind:?} cycle={cycle} free={before} active_free={peak} retired_free={after} cache={expected}"
                );
                assert_eq!(expected, 0);
                assert_eq!(bridge::Device::live_vmm_objects(), (0, 0, 0));
                if cycle != 0 {
                    assert_eq!(before, after);
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires isolated CUDA VMM hardware"]
    fn abandoned_mapping_releases_only_remaining_charge() -> Result<()> {
        let gpu = CudaBackend::new(9, LIMITS)?;
        let idle = bridge::Device::live_vmm_objects();
        for enable in [true, false] {
            let owner = Mapping::reserve(&gpu, CHUNK, enable)?;
            owner.borrow_mut().grow(&gpu.device, CHUNK)?;
            assert!(matches!(
                owner.borrow_mut().grow(&gpu.device, 2 * CHUNK),
                Err(ExecutorError::OutOfBounds(_))
            ));
            assert_eq!(cache(&gpu), CHUNK);
            drop(owner);
            assert_eq!(cache(&gpu), 0);
            assert_eq!(bridge::Device::live_vmm_objects(), idle);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires isolated CUDA VMM hardware"]
    fn rejected_growth_preserves_data_and_charge() -> Result<()> {
        let backend = CudaBackend::new(
            2,
            ResourceLimits {
                max_total_bytes: CHUNK + 8,
                max_allocation_bytes: CHUNK,
                ..LIMITS
            },
        )?;
        let slot = backend.reserve_kv(layout()?, OPTIONS)?;
        backend.resize_kv(&slot, 64)?;
        touch(&backend, &slot, 7, Some(41))?;
        assert!(matches!(
            backend.resize_kv(&slot, 65),
            Err(ExecutorError::ResourceLimit(_))
        ));
        assert_eq!(backend.kv_stats(&slot)?.backed_rows, 64);
        assert_eq!(cache(&backend), CHUNK + 8);
        assert_eq!(touch(&backend, &slot, 7, None)?, 41);
        Ok(())
    }

    #[test]
    #[ignore = "requires isolated CUDA VMM hardware"]
    fn saturated_rollback_reuses_table_and_readmits_growth() -> Result<()> {
        let limit = 2 * CHUNK + 24;
        let backend = CudaBackend::new(
            5,
            ResourceLimits {
                max_total_bytes: limit,
                max_allocation_bytes: 2 * CHUNK,
                ..LIMITS
            },
        )?;
        let slot = backend.reserve_kv(layout()?, OPTIONS)?;
        backend.resize_kv(&slot, 65)?;
        assert_eq!(backend.kv_stats(&slot)?.backing, KvBacking::CudaVmm);
        assert_eq!(cache(&backend), limit);
        touch(&backend, &slot, 7, Some(41))?;

        // No spare bytes for a smaller table. Undo must still unmap the
        // second chunk, keeping the old descriptors charged and reusable.
        backend.resize_kv(&slot, 1)?;
        let stats = backend.kv_stats(&slot)?;
        assert_eq!(stats.backed_rows, 1);
        assert_eq!(stats.physical_bytes, CHUNK);
        assert_eq!(stats.table_bytes, 24);
        assert_eq!(cache(&backend), CHUNK + 24);
        backend.resize_kv(&slot, 65)?;
        assert_eq!(cache(&backend), limit);
        assert_eq!(touch(&backend, &slot, 7, None)?, 41);
        assert_eq!(touch(&backend, &slot, CHUNK, Some(17))?, 17);
        backend.resize_kv(&slot, 0)?;
        assert_eq!(cache(&backend), 0);
        Ok(())
    }

    #[test]
    #[ignore = "requires isolated CUDA VMM hardware"]
    fn tables_track_mapped_pages_and_retire_with_their_submission() -> Result<()> {
        let backend = CudaBackend::new(4, LIMITS)?;
        let layout = KvLayout::new(1 << 30, 1, 1, 64)?;
        let slot = backend.reserve_kv(layout, OPTIONS)?;
        backend.resize_kv(&slot, 1)?;
        let first = backend.kv_stats(&slot)?;
        assert_eq!(first.backing, KvBacking::CudaVmm);
        assert_eq!(first.table_bytes, 248 * 8);
        let old = backend.kv_table(&slot, 1)?;
        let weak = Rc::downgrade(&old.allocation);
        drop(old);
        backend.resize_kv(&slot, 248 * 64 + 1)?;
        let second = backend.kv_stats(&slot)?;
        assert_eq!(second.physical_bytes, 2 * CHUNK);
        assert_eq!(second.table_bytes, (248 + 496) * 8);
        assert_eq!(cache(&backend), second.physical_bytes + second.table_bytes);
        assert!(weak.upgrade().is_some());
        let device = &backend.device;
        let completion = device.submit(device.prepare_submission()?)?;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while completion.get().is_none() {
            assert!(
                std::time::Instant::now() < deadline,
                "CUDA table retirement timed out"
            );
            device.reap();
            std::thread::yield_now();
        }
        assert!(matches!(completion.get(), Some(Ok(()))));
        assert!(weak.upgrade().is_none());
        assert_eq!(cache(&backend), 2 * CHUNK + 496 * 8);
        backend.resize_kv(&slot, 1)?;
        assert_eq!(cache(&backend), CHUNK + first.table_bytes);
        backend.resize_kv(&slot, 0)?;
        assert_eq!(cache(&backend), 0);
        Ok(())
    }

    #[test]
    #[ignore = "requires isolated CUDA VMM hardware"]
    fn greedy_graph_packed_pin_rollback_preserves_earlier_batch() -> Result<()> {
        let gpu = CudaBackend::new(6, LIMITS)?;
        let a = gpu.reserve_kv(layout()?, OPTIONS)?;
        let b = gpu.reserve_kv(layout()?, OPTIONS)?;
        gpu.resize_kv(&a, 65)?;
        gpu.resize_kv(&b, 2)?;
        gpu.kv_table(&a, 1)?;
        let first = gpu
            .graph_binding(&a, 1, 1)?
            .ok_or(ExecutorError::WrongBackend)?;
        let second = gpu
            .graph_binding(&b, 1, 1)?
            .ok_or(ExecutorError::WrongBackend)?;
        gpu.resize_kv(&b, 0)?;
        let result = gpu.with_kv_pins(|| {
            first.pin(&gpu)?;
            second.pin(&gpu)
        });
        assert!(result.is_err());
        assert_eq!(gpu.device.batch_kv.borrow().len(), 1);
        gpu.resize_kv(&a, 0)?;
        assert_eq!(gpu.kv_stats(&a)?.physical_bytes, CHUNK);
        assert_eq!(gpu.kv_stats(&a)?.table_bytes, 24);
        drop(a);
        assert_eq!(cache(&gpu), CHUNK + 24);
        gpu.device.batch_kv.borrow_mut().clear();
        assert_eq!(cache(&gpu), 0);
        Ok(())
    }

    #[test]
    #[ignore = "requires isolated CUDA VMM hardware"]
    fn kv_branch_floor_and_rollback() -> Result<()> {
        use minifield_engine_api::{InferenceOps, KvOps, KvWrite};
        let mut gpu = CudaBackend::new(7, LIMITS)?;
        let root = gpu.reserve_kv(layout()?, OPTIONS)?;
        gpu.resize_kv(&root, 65)?;
        let shape = Shape::new(&[65, 1024])?;
        let keys = gpu.allocate_f32(shape)?;
        let values = gpu.allocate_f32(shape)?;
        for layer in 0..root.layout().layers() {
            gpu.kv_append_int8(
                KvWrite {
                    slot: &root,
                    layer,
                    start: 0,
                    rows: 65,
                    input_offset: 0,
                },
                &keys,
                &values,
            )?;
        }
        crate::graph_assets::finish(gpu.fence()?);
        let storage = gpu.kv_storage(&root)?;
        let before = cache(&gpu);
        storage.state.borrow_mut().floor = u64::MAX;
        assert!(matches!(
            gpu.reserve_branch(&root, 65, OPTIONS),
            Err(ExecutorError::ResourceLimit(_))
        ));
        assert_eq!(cache(&gpu), before);
        assert_eq!(root.protected_rows(), 0);
        storage.state.borrow_mut().floor = 0;
        let child = gpu.reserve_branch(&root, 65, OPTIONS)?;
        let original = gpu.kv_stats(&child)?;
        let state = &gpu.kv_storage(&child)?.state;
        state.borrow_mut().floor = gpu.memory_info()?.0 - CHUNK - 16 + 1;
        assert!(matches!(
            gpu.resize_kv(&child, 65),
            Err(ExecutorError::ResourceLimit(_))
        ));
        assert_eq!(gpu.kv_stats(&child)?, original);
        assert_eq!(cache(&gpu), before + 8);
        state.borrow_mut().floor = 0;
        gpu.resize_kv(&child, 65)?;
        assert_eq!(cache(&gpu), before + CHUNK + 16);
        gpu.resize_kv(&root, 0)?;
        assert_eq!(cache(&gpu), 2 * CHUNK + 16);
        drop(child);
        assert_eq!(cache(&gpu), 0);
        Ok(())
    }

    #[test]
    #[ignore = "requires isolated CUDA VMM hardware"]
    fn kv_branch_rejected_regrowth_releases_rebased_reservation() -> Result<()> {
        use minifield_engine_api::{InferenceOps, KvOps, KvWrite};

        let mut gpu = CudaBackend::new(8, LIMITS)?;
        let idle = bridge::Device::live_vmm_objects();
        let root = gpu.reserve_kv(KvLayout::new(192, 1, 1, 64)?, OPTIONS)?;
        gpu.resize_kv(&root, 128)?;
        let shape = Shape::new(&[128, 64])?;
        let keys = gpu.allocate_f32(shape)?;
        let values = gpu.allocate_f32(shape)?;
        gpu.kv_append_int8(
            KvWrite {
                slot: &root,
                layer: 0,
                start: 0,
                rows: 128,
                input_offset: 0,
            },
            &keys,
            &values,
        )?;
        crate::graph_assets::finish(gpu.fence()?);
        let root_only = bridge::Device::live_vmm_objects();
        let child = gpu.reserve_branch(&root, 128, OPTIONS)?;
        gpu.copy_range(&root, &child, 0, 128)?;
        gpu.resize_kv(&child, 64)?;
        let trimmed = gpu.kv_stats(&child)?;
        assert_eq!(trimmed.virtual_bytes, 0);
        assert_eq!(bridge::Device::live_vmm_objects(), root_only);
        let before = cache(&gpu);
        let state = &gpu.kv_storage(&child)?.state;
        state.borrow_mut().floor = u64::MAX;
        assert!(matches!(
            gpu.resize_kv(&child, 65),
            Err(ExecutorError::ResourceLimit(_))
        ));
        assert_eq!(gpu.kv_stats(&child)?, trimmed);
        assert_eq!(bridge::Device::live_vmm_objects(), root_only);
        assert_eq!(cache(&gpu), before);
        assert_eq!(root.protected_rows(), 64);
        child.validate_history(0, 64)?;

        state.borrow_mut().floor = 0;
        gpu.resize_kv(&child, 65)?;
        assert_eq!(gpu.kv_stats(&child)?.virtual_bytes, CHUNK);
        let live = bridge::Device::live_vmm_objects();
        assert_eq!(live, (root_only.0 + 1, root_only.1 + 1, root_only.2 + 1));
        gpu.resize_kv(&child, 129)?;
        assert_eq!(bridge::Device::live_vmm_objects(), live);
        child.validate_history(0, 64)?;
        drop((child, root));
        assert_eq!(bridge::Device::live_vmm_objects(), idle);
        assert_eq!(cache(&gpu), 0);
        Ok(())
    }

    #[test]
    #[ignore = "requires isolated CUDA VMM hardware"]
    fn competing_contexts_observe_one_floor() {
        let (left_tx, left_rx) = channel();
        let (right_tx, right_rx) = channel();
        let floor = OnceLock::new();
        std::thread::scope(|scope| {
            let worker = |tx: Sender<()>, rx: Receiver<()>| -> Result<bool> {
                let rendezvous = || {
                    tx.send(())
                        .map_err(|_| ExecutorError::BackendFailure("peer stopped"))?;
                    rx.recv()
                        .map_err(|_| ExecutorError::BackendFailure("peer stopped"))
                };
                let backend = CudaBackend::new(3, LIMITS)?;
                let slot = backend.reserve_kv(layout()?, OPTIONS)?;
                backend.resize_kv(&slot, 1)?;
                assert_eq!(backend.kv_stats(&slot)?.backing, KvBacking::CudaVmm);
                backend.resize_kv(&slot, 65)?;
                backend.resize_kv(&slot, 1)?;
                rendezvous()?;
                let free = backend.memory_info()?.0;
                // Growth maps one chunk and replaces the one-entry table
                // with three entries before the old table can be retired.
                let shared = *floor.get_or_init(|| free - CHUNK - 3 * 8);
                let storage = backend.kv_storage(&slot)?;
                storage.state.borrow_mut().floor = shared + 1;
                assert!(matches!(
                    backend.resize_kv(&slot, 65),
                    Err(ExecutorError::ResourceLimit(_))
                ));
                storage.state.borrow_mut().floor = shared;
                rendezvous()?;
                let result = backend.resize_kv(&slot, 65);
                let won = result.is_ok();
                if !won {
                    assert!(matches!(result, Err(ExecutorError::ResourceLimit(_))));
                }
                rendezvous()?;
                if won {
                    backend.resize_kv(&slot, 1)?;
                }
                rendezvous()?;
                if !won {
                    backend.resize_kv(&slot, 65)?;
                }
                eprintln!("free={free} floor={shared} won={won}");
                rendezvous()?;
                Ok(won)
            };
            let a = scope.spawn(move || worker(left_tx, right_rx));
            let b = scope.spawn(move || worker(right_tx, left_rx));
            let (Ok(Ok(a)), Ok(Ok(b))) = (a.join(), b.join()) else {
                panic!("CUDA contention worker failed")
            };
            assert_ne!(a, b);
        });
    }
}
