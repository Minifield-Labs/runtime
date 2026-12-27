//! Generate matched classifier requests or measure native, completed KV operations.
use serde_json::{Value, json};
use std::{fs, path::Path};

type Result<T, E = Box<dyn std::error::Error>> = std::result::Result<T, E>;

fn classifier() -> Result<(Value, Vec<u8>)> {
    let config = json!({
        "hidden_size":128,"intermediate_size":256,"block_auto_adjust_ff_dim":false,
        "num_hidden_layers":1,"layer_types":["full_attention"],"num_attention_heads":4,
        "num_key_value_heads":2,"head_dim":64,"rope_theta":10000,"norm_eps":0.00001,
        "tie_word_embeddings":true,"vocab_size":32,"max_position_embeddings":4096,
        "num_labels":2,"dtype":"float32"
    });
    let mut header = json!({});
    let mut weights = Vec::new();
    let mut seed = 19_u32;
    for (name, rows, cols) in [
        ("model.embed_tokens", 32, 128),
        ("model.embedding_norm", 1, 128),
        ("model.layers.0.operator_norm", 1, 128),
        ("model.layers.0.ffn_norm", 1, 128),
        ("model.layers.0.self_attn.q_layernorm", 1, 64),
        ("model.layers.0.self_attn.k_layernorm", 1, 64),
        ("model.layers.0.self_attn.q_proj", 256, 128),
        ("model.layers.0.self_attn.k_proj", 128, 128),
        ("model.layers.0.self_attn.v_proj", 128, 128),
        ("model.layers.0.self_attn.out_proj", 128, 256),
        ("model.layers.0.feed_forward.w1", 256, 128),
        ("model.layers.0.feed_forward.w3", 256, 128),
        ("model.layers.0.feed_forward.w2", 128, 256),
        ("classification_head", 2, 128),
    ] {
        let start = weights.len();
        for index in 0..rows * cols {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let noise = f32::from(seed.to_be_bytes()[0]) - 127.5;
            let value = match name {
                "model.embed_tokens" if index / cols == index % cols => 2.0,
                "model.embed_tokens" => noise / 512.0,
                "classification_head" => {
                    if index / cols == index % cols {
                        0.125
                    } else {
                        0.0
                    }
                }
                _ if rows == 1 => 1.0,
                _ => noise / 4096.0,
            };
            weights.extend_from_slice(&value.to_le_bytes());
        }
        let shape = if rows == 1 {
            json!([cols])
        } else {
            json!([rows, cols])
        };
        header[format!("{name}.weight")] =
            json!({"shape":shape,"dtype":"F32","data_offsets":[start,weights.len()]});
    }
    let mut encoded = serde_json::to_vec(&header)?;
    encoded.resize(encoded.len().next_multiple_of(8), b' ');
    let mut file = u64::try_from(encoded.len())?.to_le_bytes().to_vec();
    file.extend(encoded);
    file.extend(weights);
    Ok((config, file))
}

fn prepare(dir: &Path, backend: &str) -> Result<()> {
    if !dir.is_absolute() {
        return Err("use an absolute external scratch directory".into());
    }
    if !dir.exists() {
        let parent = dir
            .parent()
            .ok_or("scratch requires a parent")?
            .canonicalize()?;
        if parent.ancestors().any(|p| p.join(".git").exists()) {
            return Err("scratch must be outside Git".into());
        }
        fs::create_dir(dir)?;
    }
    let dir = dir.canonicalize()?;
    if dir.ancestors().any(|p| p.join(".git").exists()) || fs::read_dir(&dir)?.next().is_some() {
        return Err("scratch must be empty and outside Git".into());
    }
    let (config, weights) = classifier()?;
    fs::write(dir.join("config.json"), serde_json::to_vec(&config)?)?;
    fs::write(dir.join("model.safetensors"), weights)?;
    let tokenizer = dir.join("tokenizer.json");
    fs::write(&tokenizer, b"{}")?; // Frozen IDs bypass tokenization.
    let inputs = dir.join("inputs.json");
    let cases = [0, 1].map(|tail| {
        let mut ids: Vec<_> = (0..345).map(|i| 2 + i % 30).collect();
        ids.extend([tail + 2, tail]);
        json!({"id":format!("tail-{tail}"),"token_ids":ids})
    });
    fs::write(
        &inputs,
        serde_json::to_vec(&json!({"schema_version":1,"task":"classifier","cases":cases}))?,
    )?;
    for mode in ["full", "cached"] {
        let mut request = json!({"schema_version":1,"task":"classifier","classes":2,"context":4096,
            "backend":format!("native_{backend}"),"arithmetic":"f32","mode":mode,"bundle":dir,
            "tokenizer":tokenizer,"inputs":inputs,"phase":"measure","warmups":2,"measured_cycles":6,
            "deadline_seconds":120,"lut2_mode":"off","max_lut2_bytes":0});
        fs::write(
            dir.join(format!("{mode}.json")),
            serde_json::to_vec(&request)?,
        )?;
        request["kv_precision"] = json!("int8_g64");
        fs::write(
            dir.join(format!("{mode}-int8.json")),
            serde_json::to_vec(&request)?,
        )?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let usage = "--backend metal|cuda --prepare DIR | --backend metal|cuda --bench";
    let [flag, device, action, rest @ ..] = args.as_slice() else {
        return Err(usage.into());
    };
    if flag != "--backend" || !matches!(device.as_str(), "metal" | "cuda") {
        return Err(usage.into());
    }
    match (action.as_str(), rest) {
        ("--prepare", [dir]) => prepare(Path::new(dir), device),
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        ("--bench", []) if device == native::DEVICE => native::bench(),
        _ => Err(usage.into()),
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
mod native {
    use super::{Result, Value, json};
    #[cfg(target_os = "linux")]
    use minifield_backend_cuda::CudaBackend as Backend;
    #[cfg(target_os = "macos")]
    use minifield_backend_metal::MetalBackend as Backend;
    use minifield_engine_api::{
        CompletionPoll, GqaSpec, InferenceCompletion, InferenceOps, KvLayout, KvOptions,
        KvPrecision, KvRead, KvSlot, KvWrite, ResourceLimits, Shape,
    };
    use std::{
        collections::BTreeMap,
        time::{Duration, Instant},
    };

    pub const DEVICE: &str = if cfg!(target_os = "linux") {
        "cuda"
    } else {
        "metal"
    };
    type Buffer = <Backend as InferenceOps>::Buffer;
    const HEADS: usize = 8;
    const DIM: usize = 128;
    const WIDTH: usize = HEADS * DIM;
    const STARTS: [u32; 8] = [64, 129, 63, 128, 65, 191, 127, 192];
    const ORDER: [usize; 8] = [3, 7, 0, 6, 2, 5, 1, 4];
    const TOP: f32 = 127.0 / 128.0;
    const DIRECT: &str = "kv_append_int8";
    const INDIRECT: &str = "kv_append_int8_indirect";
    const FLASH: &str = "attention_flash_int8";

    fn wait<C: InferenceCompletion>(mut work: C) -> Result<C::Output> {
        let start = Instant::now();
        loop {
            match work.poll_step() {
                CompletionPoll::Ready(result) => return Ok(result?),
                CompletionPoll::Pending if start.elapsed() < Duration::from_secs(30) => {
                    std::thread::yield_now();
                }
                CompletionPoll::Pending => return Err("completion deadline".into()),
            }
        }
    }

    fn backend(owner: u64) -> Result<Backend> {
        Ok(Backend::new(
            owner,
            ResourceLimits {
                max_allocation_bytes: 1 << 28,
                max_total_bytes: 1 << 30,
                max_pending_operations: 4096,
            },
        )?)
    }

    fn reserve(device: &Backend, n: usize) -> Result<Vec<KvSlot>> {
        let kv = device.kv_ops().ok_or("missing native KV operations")?;
        let layout = KvLayout::new(4096, 1, u32::try_from(HEADS)?, u32::try_from(DIM)?)?;
        let options = KvOptions {
            precision: KvPrecision::Int8G64,
            ..KvOptions::default()
        };
        (0..n).map(|_| Ok(kv.reserve(layout, options)?)).collect()
    }

    fn memory(device: &Backend, slot: &KvSlot, live: u32) -> Result<Value> {
        let stats = device.kv_ops().ok_or("missing KV")?.stats(slot)?;
        let codes = u64::from(live) * 2 * u64::try_from(WIDTH)?;
        let scales = codes / 32;
        Ok(
            json!({"backing":format!("{:?}",stats.backing),"va_bytes":stats.virtual_bytes,
            "capacity_bytes":stats.capacity_bytes,"backed_rows":stats.backed_rows,"live_rows":live,
            "codes":codes,"scales":scales,"page_padding":stats.payload_bytes-codes-scales,
            "allocation_padding":stats.padding_bytes,"physical":stats.physical_bytes,"metadata":stats.table_bytes,
            "active_f32":4*codes,"active_f16":2*codes,"capacity_f32":4096*2*WIDTH*4}),
        )
    }

    fn growth() -> Result<Value> {
        let device = backend(1)?;
        let kv = device.kv_ops().ok_or("missing KV")?;
        let baseline = device.resource_report().cache_bytes;
        let slots = reserve(&device, 8)?;
        let idle = device.resource_report().cache_bytes;
        let mut trace = Vec::new();
        for rows in [63, 64, 65, 1024, 1025, 129, 64, 0] {
            let start = Instant::now();
            for slot in &slots {
                kv.resize(slot, rows)?;
            }
            wait(device.fence()?)?;
            let ns = start.elapsed().as_nanos();
            trace.push(
                json!({"rows":rows,"ns":ns,"slot":memory(&device,&slots[0],0)?,
                "cache":device.resource_report().cache_bytes}),
            );
        }
        drop(slots);
        wait(device.fence()?)?;
        let closed = device.resource_report().cache_bytes;
        if closed != baseline {
            return Err("cache not released".into());
        }
        Ok(
            json!({"slots":8,"idle_cache":idle,"baseline_cache":baseline,"closed_cache":closed,
            "peak":device.peak_accounted_bytes()?,"resize":trace}),
        )
    }

    // Each arm owns an independent peak ledger. Both see the same inputs, in
    // the same order, including the history restored before each timed batch.
    struct Arm {
        device: Backend,
        slots: Vec<KvSlot>,
        history: (Buffer, Buffer),
        append: (Buffer, Buffer),
        query: Buffer,
        out: Buffer,
        indirect: bool,
        samples: Vec<i64>,
        flashes: Vec<u128>,
        deltas: Vec<BTreeMap<&'static str, u64>>,
        peak_delta: u64,
        max_error: f32,
        decisions: Vec<usize>,
    }

    fn marker(row: usize, head: usize) -> Result<f32> {
        Ok(f32::from(u16::try_from(row * HEADS + head + 1)?) / 128.0)
    }

    fn upload(device: &mut Backend, values: &[f32], width: usize) -> Result<Buffer> {
        Ok(device.upload_f32(
            Shape::new(&[u64::try_from(values.len() / width)?, u64::try_from(width)?])?,
            values,
        )?)
    }

    impl Arm {
        fn new(n: usize, indirect: bool) -> Result<Self> {
            let mut device = backend(if indirect { 3 } else { 2 })?;
            let slots = reserve(&device, n)?;
            let kv = device.kv_ops().ok_or("missing KV")?;
            for (slot, start) in slots.iter().zip(STARTS) {
                kv.resize(slot, start + 1)?;
            }
            // Exact grid inputs: K=0 throughout history. Every V has a
            // separated winner. The new row changes it and encodes slot/head.
            let mut values = vec![0.0; 193 * WIDTH];
            let hist_k = upload(&mut device, &values, WIDTH)?;
            for head in values.chunks_exact_mut(DIM) {
                head[0] = TOP;
            }
            let hist_v = upload(&mut device, &values, WIDTH)?;
            let mut keys = vec![0.0; n * WIDTH];
            let mut vals = vec![0.0; n * WIDTH];
            for (i, (k, v)) in keys
                .chunks_exact_mut(DIM)
                .zip(vals.chunks_exact_mut(DIM))
                .enumerate()
            {
                k[..64].fill(TOP);
                v[1] = TOP;
                v[2] = marker(i / HEADS, i % HEADS)?;
            }
            let append = (
                upload(&mut device, &keys, WIDTH)?,
                upload(&mut device, &vals, WIDTH)?,
            );
            let query = upload(&mut device, &[1.25; 2 * WIDTH], 2 * WIDTH)?;
            let out = device.allocate_f32(Shape::new(&[1, u64::try_from(2 * WIDTH)?])?)?;
            Ok(Self {
                device,
                slots,
                history: (hist_k, hist_v),
                append,
                query,
                out,
                indirect,
                samples: vec![],
                flashes: vec![],
                deltas: vec![],
                peak_delta: 0,
                max_error: 0.0,
                decisions: vec![],
            })
        }

        fn restore(&self) -> Result<()> {
            let kv = self.device.kv_ops().ok_or("missing KV")?;
            for (slot, start) in self.slots.iter().zip(STARTS) {
                kv.kv_append_int8(
                    KvWrite {
                        slot,
                        layer: 0,
                        start: 0,
                        rows: start + 1,
                        input_offset: 0,
                    },
                    &self.history.0,
                    &self.history.1,
                )?;
            }
            wait(self.device.fence()?)
        }

        fn batch(&mut self, measure: bool) -> Result<()> {
            self.restore()?;
            let kv = self.device.kv_ops().ok_or("missing KV")?;
            let before = self.device.dispatch_counts();
            let peak = self.device.peak_accounted_bytes()?;
            let n = self.slots.len();
            let begin = Instant::now();
            let writes: Vec<_> = ORDER[..n]
                .iter()
                .zip(0_u32..)
                .map(|(&index, input_offset)| {
                    let i = index % n;
                    KvWrite {
                        slot: &self.slots[i],
                        layer: 0,
                        start: STARTS[i],
                        rows: 1,
                        input_offset,
                    }
                })
                .collect();
            if self.indirect {
                kv.kv_append_int8_indirect(&writes, &self.append.0, &self.append.1)?;
            } else {
                for write in writes {
                    kv.kv_append_int8(write, &self.append.0, &self.append.1)?;
                }
            }
            wait(self.device.fence()?)?;
            let ns = i64::try_from(begin.elapsed().as_nanos())?;
            self.peak_delta = self
                .peak_delta
                .max(self.device.peak_accounted_bytes()? - peak);
            let mut delta = self.device.dispatch_counts();
            for (name, count) in before {
                let current = delta.get_mut(name).ok_or("disappeared counter")?;
                *current = current.checked_sub(count).ok_or("decreased counter")?;
            }
            delta.retain(|_, count| *count != 0);
            let expected = if self.indirect {
                (INDIRECT, 1)
            } else {
                (DIRECT, u64::try_from(n)?)
            };
            if delta.len() != 1 || delta.get(expected.0) != Some(&expected.1) {
                return Err(format!("unexpected append dispatch: {delta:?}").into());
            }
            if measure {
                self.samples.push(ns);
                self.deltas.push(delta);
            }
            Ok(())
        }

        fn attention(&mut self, measure: bool) -> Result<Vec<f32>> {
            let kv = self.device.kv_ops().ok_or("missing KV")?;
            let spec = GqaSpec::new(16, 8, 128)?;
            let before = self
                .device
                .dispatch_counts()
                .get(FLASH)
                .copied()
                .unwrap_or(0);
            let mut output = Vec::new();
            self.decisions.clear();
            for (i, slot) in self.slots.iter().enumerate() {
                let start = STARTS[i];
                let row = ORDER[..self.slots.len()]
                    .iter()
                    .position(|index| index % self.slots.len() == i)
                    .ok_or("slot permutation")?;
                for pos in [start - 1, start] {
                    let read = KvRead {
                        slot,
                        layer: 0,
                        first_visible: 0,
                        query_start: pos,
                        rows: 1,
                        query_offset: 0,
                        output_offset: 0,
                    };
                    let begin = Instant::now();
                    kv.causal_gqa_int8(&mut self.out, &self.query, read, spec)?;
                    wait(self.device.fence()?)?;
                    if measure {
                        self.flashes.push(begin.elapsed().as_nanos());
                    }
                    let values = wait(self.device.read_f32_async(&self.out)?)?;
                    if values.len() != 2 * WIDTH {
                        return Err("invalid GQA output length".into());
                    }
                    let score = (64.0 * 1.25 * TOP / 128_f32.sqrt()).exp();
                    let p = if pos == start {
                        score / (score + f32::from(u16::try_from(start)?))
                    } else {
                        0.0
                    };
                    for (head, lanes) in values.chunks_exact(DIM).enumerate() {
                        let mut winner = 0;
                        for (lane, &actual) in lanes.iter().enumerate() {
                            let target = match lane {
                                0 => (1.0 - p) * TOP,
                                1 => p * TOP,
                                2 => p * marker(row, head / 2)?,
                                _ => 0.0,
                            };
                            let error = (actual - target).abs();
                            if !error.is_finite() || error > 3e-4 + 3e-4 * target.abs() {
                                return Err("GQA reference mismatch".into());
                            }
                            self.max_error = self.max_error.max(error);
                            if actual > lanes[winner] {
                                winner = lane;
                            }
                        }
                        if winner != usize::from(pos == start) {
                            return Err("wrong GQA winner".into());
                        }
                        self.decisions.push(winner);
                    }
                    output.extend(values);
                }
            }
            let after = self
                .device
                .dispatch_counts()
                .get(FLASH)
                .copied()
                .ok_or("no packed attention")?;
            if after - before != 2 * u64::try_from(self.slots.len())? {
                return Err("unexpected packed flash count".into());
            }
            Ok(output)
        }

        fn report(&self) -> Result<Value> {
            let slots = self
                .slots
                .iter()
                .zip(STARTS)
                .map(|(slot, start)| memory(&self.device, slot, start + 1))
                .collect::<Result<Vec<_>>>()?;
            Ok(
                json!({"slots":slots,"append_ns":summary(&self.samples),"append_dispatch":self.deltas,
                "max_append_peak_increment":self.peak_delta,"peak_accounted":self.device.peak_accounted_bytes()?,
                "flash_ns":self.flashes,"dispatch_total":self.device.dispatch_counts(),"max_error":self.max_error,"argmax":self.decisions}),
            )
        }
    }

    fn summary(samples: &[i64]) -> Value {
        let mut ordered = samples.to_vec();
        ordered.sort_unstable();
        let mid = ordered.len() / 2;
        let median = i64::midpoint(ordered[mid - 1], ordered[mid]);
        let spread = ordered[ordered.len() - 1].abs_diff(ordered[0]);
        json!({"samples":samples,"median":median,"min":ordered.first(),"max":ordered.last(),"spread":spread})
    }

    fn paired(n: usize) -> Result<Value> {
        let mut a = Arm::new(n, false)?;
        let mut b = Arm::new(n, true)?;
        for i in 0..12 {
            let measure = i >= 2;
            if i % 2 == 0 {
                a.batch(measure)?;
                b.batch(measure)?;
            } else {
                b.batch(measure)?;
                a.batch(measure)?;
            }
            let direct = a.attention(measure)?;
            let indirect = b.attention(measure)?;
            if direct
                .iter()
                .zip(indirect)
                .any(|(&x, y)| (x - y).abs() > 3e-4 + 3e-4 * x.abs())
                || a.decisions != b.decisions
            {
                return Err("direct and indirect GQA differ".into());
            }
        }
        let diff: Vec<_> = a
            .samples
            .iter()
            .zip(&b.samples)
            .map(|(x, y)| x - y)
            .collect();
        Ok(
            json!({"device":format!("{:?}",a.device.device_info()),"n":n,"starts":&STARTS[..n],
            "order":ORDER[..n].iter().map(|i|i%n).collect::<Vec<_>>(),"direct":a.report()?,"indirect":b.report()?,
            "direct_minus_indirect_ns":summary(&diff),"indirect_wins":diff.iter().filter(|&&d|d>0).count()}),
        )
    }

    #[test]
    #[ignore = "requires a native device"]
    fn kv_boundary_append_preserves_visible_neighbor_and_head_mapping() -> Result<()> {
        for n in [1, 8] {
            let mut direct = Arm::new(n, false)?;
            let mut indirect = Arm::new(n, true)?;
            direct.batch(false)?;
            indirect.batch(false)?;
            let lhs = direct.attention(false)?;
            let rhs = indirect.attention(false)?;
            assert!(
                lhs.iter()
                    .zip(rhs)
                    .all(|(&x, y)| (x - y).abs() <= 3e-4 + 3e-4 * x.abs())
            );
            assert_eq!(direct.decisions, indirect.decisions);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a native device"]
    fn kv_resources_released_after_grow_and_truncate() -> Result<()> {
        let trace = growth()?;
        assert_eq!(trace["baseline_cache"], trace["closed_cache"]);
        let samples = trace["resize"].as_array().ok_or("missing resize samples")?;
        assert!(
            samples[4]["cache"].as_u64().ok_or("cache")?
                > trace["idle_cache"].as_u64().ok_or("idle")?
        );
        assert_eq!(samples[7]["cache"], trace["idle_cache"]);
        Ok(())
    }

    pub fn bench() -> Result<()> {
        let lifecycle = growth()?;
        let singleton = paired(1)?;
        let batch = paired(8)?;
        println!(
            "{}",
            json!({"backend":DEVICE,"capacity":4096,"query_heads":16,"kv_heads":HEADS,"dim":DIM,
            "warmups":2,"lifecycle":lifecycle,"pairs":[singleton,batch]})
        );
        Ok(())
    }
}
