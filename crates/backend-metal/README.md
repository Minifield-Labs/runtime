# Native Metal backend

`MetalBackend` implements `InferenceOps` and `EncoderOps` directly through Apple's Metal framework. It owns its device, queue, buffers, MSL pipelines and completion tracking. It has no WebGPU dependency.

```rust,ignore
use minifield_backend_metal::MetalBackend;
use minifield_engine_api::ResourceLimits;

let backend = MetalBackend::new(1, ResourceLimits {
    max_allocation_bytes: 2 << 30,
    max_total_bytes: 8 << 30,
    max_pending_operations: 64,
})?;
```

Construction requires macOS and an actual Metal device. Other targets compile a construction rejection, preserving portable workspace builds.

## Shader compilation

Metal ignores kernel cache settings and never accesses the cache directory. On macOS with the optional Metal 3 toolchain, Cargo embeds a compiled library. If the toolchain is absent or the device rejects the embedded library or its pipelines, the backend compiles the built-in MSL source at startup. Both paths disable fast math.

To enable offline compilation, install the Metal toolchain before building and check that `xcrun -sdk macosx metal -v` finds the compiler. Rebuild the crate after installing the toolchain. Shader compilation errors with a supported compiler fail the build.

## Execution and ownership

Operations record adjacent dispatches through one serial compute encoder in a retained-reference `MTLCommandBuffer`. Copies and submission end the encoder; a later dispatch starts a new one. `fence()` and `read_f32_async()` submit. Their `poll_step()` reads command status and returns pending or terminal completion without blocking.

Each batch keeps `Rc` ownership of every referenced allocation. Submitted batches remain in a backend-owned queue until completion, even if callers drop buffers or completion handles. Abandoned model tasks transfer their fence and buffers into `MetalFenceRetirement`; foreign-instance rejections return the full payload intact.

Submitted work can't be cancelled. `cancel()` reports `Unsupported`, allowing the executor to retain the real unresolved fence. Readback copies into private shared staging before submission, so later writes can't change that snapshot.

Allocations aren't pooled yet. Dropping an allocation releases its class charge only after its last queued or submitted owner releases it. New shared storage is zeroed before encoding; uploads initialize it before GPU access. CPU reads only touch private staging after its copy command completes.

## Math and stored encodings

Dense arithmetic, activations, default caches and accumulation use F32. Model loaders handle dense FP16 storage. Packed matrices execute directly from canonical U8 code streams and decoded F32 group-128 scales:

- Ternary: 4 two-bit codes per byte, LSB first, `(code - 1) * scale`.
- NF4: 2 four-bit codebook indices per byte, low nibble first.
- INT8: signed two's-complement bytes multiplied by group scales.

An [opt-in split INT8 vocabulary head](../../docs/architecture.md#opt-in-signed-int8-vocabulary-heads) can screen batches of 8 to 16 rows on supported devices. Other batch sizes use full projection from the same split weights. The allow mask applies to every row, and ties choose the lowest allowed index.

The validated model loader rejects reserved codes and malformed artifacts. Backend methods check ownership, generation, dtype, shape products, output geometry and alias policy before encoding. Fused QK admission also validates the complete key rotary descriptor before allocating or recording work.

The baseline gives each linear output a sequential reduction. Scalar attention uses a disjoint score row per query head. Admitted flash attention uses online softmax without a score buffer. Both paths apply the same window: causal attention includes the current token and up to `W - 1` previous keys; complete attention includes keys at distances less than `W` in either direction within the active segment. Without a window, the full causal prefix or active segment is visible. Padding queries produce zeros.

Causal KV cache append and history update use ordered encoders. Centered convolution isolates contiguous segments. The 2D convolution maps `[channels, height, width]` to `[output_channels, ceil(height / 2), ceil(width / 2)]` using a 3×3 filter, stride two, one cell of zero padding, channel bias and optional SiLU. It supports regular and depthwise filters.

`KvOptions` with `KvPrecision::Int8G64` opts causal attention into lossy signed INT8 storage. Each 64-channel group has a separate binary16 scale for K and V. Head width must be a multiple of 64 and the compiled pipelines must support SIMD32. Packed KV requires macOS 13 or later and Tier 2 argument buffers. Without either, packed reservation returns `Unsupported` before allocating pages. F32 doesn't require GPU address tables.

Metal backs live rows with 64-row pages and an immutable directory of Metal 3 GPU addresses. Each page must fit 32-bit byte offsets. Individual pages and directories must fit the allocation limit, not the whole logical capacity. The CUDA reserve option doesn't change Metal allocation.

On a conflicting full-attention append, the new slot shares complete pages and copies only the remaining prefix rows into private storage. Circular windows stay private. Trimming can keep a larger directory without keeping its unused pages. Queued operations retain their directory, pages and shared-prefix protection until completion, even after a slot closes. Budget for overlapping directory versions during growth. Slot statistics report reachable page bytes and directory bytes separately; the device cache charge counts each physical allocation once.

`kv_append_int8` packs a contiguous batch. `kv_append_int8_indirect` accepts up to eight writes in one dispatch, with per-write source positions and destination bindings. `attention_flash_int8` reads only visible rows, decoding in registers for F32 online softmax. Branch copies use `kv_copy_range` without an intervening blit. All four names appear in `dispatch_counts()` when recorded.

This branch implements one cooperative canonical packed family with an 8×32×32 tile and 256 complete-group threads. It stages F32 input and decoded/scaled weights, while each output retains ascending-K scalar accumulation.

Single and pair entry points cover the existing input/epilogue fusion modes and independently formatted pairs. Unsupported shapes or observed pipeline limits retain scalar dispatch.

Row RMS normalization can use one complete 256-thread group per row for widths from 256 through `u32::MAX - 255`, or a 32-lane SIMD group for smaller multiples of 32. Cooperative reductions change the F32 addition order. Incompatible shapes or pipeline limits retain scalar dispatch.

Post-RMS addition normalizes the input before adding the residual. It differs from the fused residual add followed by RMS normalization, which returns both the sum and its normalized value. LayerNorm uses the row mean and population variance, then applies gain and bias per column. Post-RMS and LayerNorm use one 32-lane SIMD group per row for admitted widths of at least 32, with a scalar fallback. The backend also supports a sigmoid gate per token and head, column bias, erf-form GELU and elementwise SiLU.

Metal fast math is disabled. Rotary parameters reproduce the portable contract's explicit F64-to-F32 frequency/trig boundaries on the host, then normalization and rotation execute on Metal. Canonical ternary remains the native path; LUT2 repacking isn't advertised.

## Counters and resource reports

`device_info()` reports the selected native device name and registry ID. `dispatch_counts()` returns the actual MSL entry points recorded, including `dense_linear`, `packed_linear`, `packed_pair`, `rms_norm_simd`, `attention` and `centered_conv`. The candidate adds `packed_linear_tile8` and `packed_pair_tile8` without renaming scalar counters; every packed operation still records one dispatch.

`resource_report()` counts physical classified storage, including allocations retained by pending work. Pending bytes include readback staging and reserved capacity for the temporary byte vector and returned F32 vector. Those host vectors each obey the per-allocation cap, while their combined reservation obeys the total cap. `peak_accounted_bytes()` preserves the highest total. Driver memory, pipelines and general process allocations need separate measurements.

## Source map

| File | Responsibility |
| --- | --- |
| `lib.rs` | Device/batch ownership, accounting, admission and public construction |
| `bridge.rs` | Audited Objective-C calls and synchronized shared-storage access |
| `bridge/native/library.rs` | Embedded library loading, MSL compilation and observed pipeline limits |
| `build.rs`, `library_source.rs` | Optional offline compiler and shared shader source |
| `operations.rs` | Finite inference operations and checked dispatch geometry |
| `packed.rs` | Canonical format inference, fixed tile selection and complete groups |
| `kernels.rs` | Finite typed native registry and stable counter names |
| `encoder.rs` | Complete-sequence attention and centered convolution |
| `completion.rs` | Pollable completions, readback snapshots and fence retirement |
| `kernels.metal` | Independent MSL kernels with parameter layouts |
| `shaders/packed_tile8.metal` | Candidate cooperative packed single/pair bodies |
| `shaders/attention_flash.metal` | Online softmax for causal and complete attention |
| `kv.rs`, `shaders/kv.metal` | Optional packed causal slots, append, branch copy and online attention |
| `shaders/fused_ops.metal` | Fused residual, normalization, rotary and short-convolution operations |

Unsafe code is denied throughout the crate and allowed only in the `bridge` module. The workspace policy remains unchanged.

## Checks

```sh
cargo +1.89.0 test --locked -p minifield-backend-metal --lib
cargo +1.89.0 clippy --locked -p minifield-backend-metal --all-targets -- -D warnings
cargo +1.89.0 check --locked -p minifield-backend-metal --target wasm32-unknown-unknown
MINIFIELD_REQUIRE_GPU=1 cargo +1.89.0 test --locked -p minifield-backend-metal --lib --test parity --test packed_tile8 -- --ignored --nocapture --test-threads=1
```

Hardware tests are explicitly ignored by portable CI. The hardware command requires actual native Metal construction and shader compilation, and fails if either is unavailable.

The hardware gate includes `--lib`, `parity` and `packed_tile8`. The parity cases cover dependent dispatches across copy/submission boundaries, RMS width boundaries, scalar and cooperative normalization, head gating, activations, regular and depthwise convolution, and windowed complete attention in scalar and flash kernels. The private unit retains two JSON records of actual compiled tile8 limits and requires their admission.

Both reference-device pipelines report execution width 32 and a 1,024-thread limit; their static allocations are 5,248 and 9,472 bytes against the device's 32,768-byte capacity.
