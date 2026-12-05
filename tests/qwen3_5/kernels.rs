//! GPU checks of the attention and Gated DeltaNet kernels on random inputs. They need
//! a GPU and CUA_S1_CUDA_LIB pointing at libqwen3_5_cuda.so, so they only run when
//! asked for:
//!
//!     CUA_S1_CUDA_LIB=$PWD/target/release/libqwen3_5_cuda.so \
//!       cargo test --release -p omni-qwen3-5-native --test kernels -- --ignored
//!
//! The prefix-state test additionally needs QWEN3_5_CHECKPOINT pointing to a
//! supported multimodal checkpoint; it loads two instances sequentially.

use std::path::PathBuf;

use half::bf16;
use omni_qwen3_5_native::cuda::{self, DeviceBuffer, Stream, api, check};

fn setup() -> Stream {
    let lib = std::env::var_os("CUA_S1_CUDA_LIB")
        .map(PathBuf::from)
        .expect("CUA_S1_CUDA_LIB must point at libqwen3_5_cuda.so");
    cuda::load(&lib).unwrap();
    cuda::set_device(0).unwrap();
    cuda::new_stream().unwrap()
}

/// Uniform values in [-amp, amp), rounded to bfloat16, from a fixed seed.
fn random(n: usize, seed: u64, amp: f32) -> Vec<bf16> {
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            bf16::from_f32(((x >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * amp)
        })
        .collect()
}

fn to_device(v: &[bf16], st: Stream) -> DeviceBuffer {
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    let buf = DeviceBuffer::new(bytes.len()).unwrap();
    // SAFETY: the buffer was allocated for these bytes.
    unsafe { cuda::upload(buf.at(0), &bytes, st).unwrap() };
    buf
}

fn f32_to_device(v: &[f32], st: Stream) -> DeviceBuffer {
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    let buf = DeviceBuffer::new(bytes.len()).unwrap();
    // SAFETY: the buffer was allocated for these bytes.
    unsafe { cuda::upload(buf.at(0), &bytes, st).unwrap() };
    buf
}

fn from_device(buf: &DeviceBuffer, n: usize, st: Stream) -> Vec<f32> {
    let mut bytes = vec![0u8; n * 2];
    // SAFETY: the buffer holds n bfloat16 values.
    unsafe { cuda::download(&mut bytes, buf.at(0), st).unwrap() };
    let (pairs, _) = bytes.as_chunks::<2>();
    pairs
        .iter()
        .map(|&b| bf16::from_le_bytes(b).to_f32())
        .collect()
}

#[test]
#[ignore = "needs a GPU and CUA_S1_CUDA_LIB"]
fn residual_rms_norm_matches_rounded_reference() {
    let st = setup();
    let eps = 1e-6f32;
    // Cua-S1 and Open-Jev widths, scalar fallbacks for other widths, and a BF16
    // element offset to exercise the scalar fallback for packed loads.
    for (d, offset) in [
        (2560usize, 0usize),
        (4096, 0),
        (4096, 1),
        (5120, 0),
        (8192, 0),
        (257, 0),
        (8448, 0),
        (5120, 1),
    ] {
        for rows in [1usize, 3, 107] {
            let n = rows * d;
            let mut residual = random(n + offset, 5, 3.0);
            let mut delta = random(n + offset, 6, 0.5);
            let mut weights = random(d + offset, 7, 0.25);
            // Exercise the BF16 rounding between addition and normalization.
            residual[offset] = bf16::ONE;
            delta[offset] = bf16::from_f32(1.0 / 256.0);
            weights[offset + 1] = bf16::from_f32(-1.0);
            let rounded: Vec<bf16> = residual[offset..]
                .iter()
                .zip(&delta[offset..])
                .map(|(r, d)| bf16::from_f32(r.to_f32() + d.to_f32()))
                .collect();
            let input = to_device(&residual, st);
            let change = to_device(&delta, st);
            let weight = to_device(&weights, st);
            let output = DeviceBuffer::new((n + offset) * 2).unwrap();
            // SAFETY: complete BF16 rows and d weights after the optional one-
            // element offset, with separate input, delta, weight, and output.
            unsafe {
                check(
                    (api().cs1_add_rms_norm)(
                        input.at(offset * 2),
                        change.at(offset * 2),
                        weight.at(offset * 2),
                        output.at(offset * 2),
                        rows as i32,
                        d as i32,
                        eps,
                        st,
                    ),
                    "residual norm",
                )
                .unwrap();
            }
            let added = from_device(&input, n + offset, st);
            assert_eq!(
                added[offset..],
                rounded.iter().map(|v| v.to_f32()).collect::<Vec<_>>(),
                "residual addition changed BF16 rounding at d={d}, offset={offset}"
            );
            if offset != 0 {
                assert_eq!(added[0], residual[0].to_f32());
            }
            let got = from_device(&output, n + offset, st);
            for (row, values) in rounded.chunks_exact(d).enumerate() {
                let ss: f64 = values.iter().map(|v| (v.to_f32() as f64).powi(2)).sum();
                let inv = ((ss / d as f64) as f32 + eps).sqrt().recip();
                for (i, value) in values.iter().enumerate() {
                    let want =
                        bf16::from_f32(value.to_f32() * inv * (1.0 + weights[offset + i].to_f32()));
                    let actual = bf16::from_f32(got[offset + row * d + i]);
                    assert!(actual.is_finite());
                    // Reduction order and CUDA rsqrt may move a value by one
                    // BF16 ULP; residual addition above must remain exact.
                    assert!(
                        actual.to_bits().abs_diff(want.to_bits()) <= 1,
                        "norm mismatch d={d}, offset={offset}, row={row}, i={i}: {actual} vs {want}"
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "needs a GPU and CUA_S1_CUDA_LIB"]
fn residual_rms_norm_vector_matches_each_unaligned_fallback() {
    let st = setup();
    let d = 4096usize;
    // Each pointer independently forces the scalar fallback on identical values.
    // Both kernels must preserve BF16 rounding and the FP32 reduction order.
    for rows in [1usize, 3, 107, 256] {
        for amp in [0.5, 32.0] {
            let n = rows * d;
            let residual = random(n, 61, amp);
            let delta = random(n, 62, amp / 8.0);
            let weights = random(d, 63, 0.25);
            let mut reference = None;
            for offsets in [
                [8usize; 4],
                [1, 8, 8, 8],
                [8, 1, 8, 8],
                [8, 8, 1, 8],
                [8, 8, 8, 1],
            ] {
                let guard = bf16::from_f32(-7.0);
                let mut host = [
                    vec![guard; n + offsets[0] + 8],
                    vec![guard; n + offsets[1] + 8],
                    vec![guard; d + offsets[2] + 8],
                    vec![guard; n + offsets[3] + 8],
                ];
                host[0][offsets[0]..offsets[0] + n].copy_from_slice(&residual);
                host[1][offsets[1]..offsets[1] + n].copy_from_slice(&delta);
                host[2][offsets[2]..offsets[2] + d].copy_from_slice(&weights);
                let buffers = host.each_ref().map(|v| to_device(v, st));
                // SAFETY: distinct allocations, complete rows and weights after
                // each BF16 offset, with eight guard elements after each region.
                unsafe {
                    check(
                        (api().cs1_add_rms_norm)(
                            buffers[0].at(offsets[0] * 2),
                            buffers[1].at(offsets[1] * 2),
                            buffers[2].at(offsets[2] * 2),
                            buffers[3].at(offsets[3] * 2),
                            rows as i32,
                            d as i32,
                            1e-6,
                            st,
                        ),
                        "vector residual norm",
                    )
                    .unwrap();
                }
                let mut actual = Vec::new();
                for i in 0..4 {
                    let got = from_device(&buffers[i], host[i].len(), st);
                    let len = if i == 2 { d } else { n };
                    assert!(got[..offsets[i]].iter().all(|v| *v == guard.to_f32()));
                    assert!(got[offsets[i] + len..].iter().all(|v| *v == guard.to_f32()));
                    let bits: Vec<_> = got[offsets[i]..offsets[i] + len]
                        .iter()
                        .map(|v| bf16::from_f32(*v).to_bits())
                        .collect();
                    if i == 1 || i == 2 {
                        let original: Vec<_> = host[i][offsets[i]..offsets[i] + len]
                            .iter()
                            .map(|v| v.to_bits())
                            .collect();
                        assert_eq!(bits, original, "read-only buffer changed");
                    } else {
                        actual.push(bits);
                    }
                }
                if let Some(expected) = &reference {
                    assert_eq!(
                        &actual, expected,
                        "rows={rows}, amp={amp}, offsets={offsets:?}"
                    );
                } else {
                    reference = Some(actual);
                }
            }
        }
    }
}

#[test]
#[ignore = "needs a GPU and CUA_S1_CUDA_LIB"]
fn silu_mul_matches_rounded_reference() {
    let st = setup();
    // Packed model widths, padded rows, and scalar fallbacks for an odd width
    // or stride. A one-element pointer offset forces the scalar path on the
    // same inputs, which must agree exactly with packed execution.
    for (width, ld) in [(8192usize, 16384usize), (17408, 34816), (64, 136), (37, 79)] {
        for rows in [1usize, 3, 107] {
            let input = random(rows * ld, 23, 12.0);
            let mut results = Vec::new();
            for offset in [0usize, 1] {
                let mut padded = vec![bf16::ZERO; offset];
                padded.extend_from_slice(&input);
                let source = to_device(&padded, st);
                let output = DeviceBuffer::new((rows * width + offset) * 2).unwrap();
                // SAFETY: complete gate/up rows and an output of rows*width
                // BF16 elements after the optional one-element offset.
                unsafe {
                    check(
                        (api().cs1_silu_mul)(
                            source.at(offset * 2),
                            ld as i32,
                            output.at(offset * 2),
                            rows as i32,
                            width as i32,
                            st,
                        ),
                        "silu_mul",
                    )
                    .unwrap();
                }
                results.push(from_device(&output, rows * width + offset, st)[offset..].to_vec());
            }
            assert_eq!(
                results[0], results[1],
                "packed/scalar mismatch at {width}/{ld}"
            );
            for (row, values) in input.chunks_exact(ld).enumerate() {
                for j in 0..width {
                    let gate = values[j].to_f32() as f64;
                    let activated = bf16::from_f64(gate / (1.0 + (-gate).exp()));
                    let want = bf16::from_f32(activated.to_f32() * values[width + j].to_f32());
                    let actual = bf16::from_f32(results[0][row * width + j]);
                    assert!(actual.is_finite());
                    assert!(
                        actual.to_bits().abs_diff(want.to_bits()) <= 1,
                        "SiLU rounding mismatch at {width}/{ld}, row={row}, j={j}: {actual} vs {want}"
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "needs a GPU and CUA_S1_CUDA_LIB"]
fn graph_replay_reads_updated_inputs_after_failed_capture() {
    let st = setup();
    // A failed recording must end capture so this stream can be captured again.
    assert!(cuda::Graph::capture(st, || anyhow::bail!("recording failed")).is_err());
    let table: Vec<bf16> = (0..24).map(|i| bf16::from_f32(i as f32)).collect();
    let weights = to_device(&table, st);
    let ids = DeviceBuffer::new(8).unwrap();
    let output = DeviceBuffer::new(32).unwrap();
    let embed = || {
        // SAFETY: two int32 ids, three embedding rows of width eight, two output rows.
        check(
            unsafe { (api().cs1_embed)(ids.at(0).cast(), weights.at(0), output.at(0), 2, 8, st) },
            "capture embed",
        )
    };
    let graph = cuda::Graph::capture(st, embed).unwrap();
    let assert_replay = |graph: &cuda::Graph, rows: [i32; 2]| {
        let bytes: Vec<u8> = rows.iter().flat_map(|id| id.to_le_bytes()).collect();
        // SAFETY: ids holds two int32 values; every id is a valid embedding row.
        unsafe { cuda::upload(ids.at(0), &bytes, st).unwrap() };
        graph.launch(st).unwrap();
        let expected: Vec<f32> = rows
            .iter()
            .flat_map(|&row| (row * 8..row * 8 + 8).map(|i| i as f32))
            .collect();
        assert_eq!(from_device(&output, 16, st), expected);
    };
    for rows in [[0i32, 1], [2, 0], [1, 2]] {
        assert_replay(&graph, rows);
    }
    // SAFETY: zero is CUDA's valid legacy default stream handle. Capturing it
    // is unsupported and must report an error without poisoning this thread.
    let default_stream: Stream = unsafe { std::mem::zeroed() };
    assert_ne!(unsafe { (api().cs1_graph_begin)(default_stream) }, 0);
    let recovered = cuda::Graph::capture(st, embed).unwrap();
    assert_replay(&recovered, [0, 1]);
    // SAFETY: a null graph handle deliberately exercises CUDA's argument error.
    assert_ne!(
        unsafe { (api().cs1_graph_launch)(std::ptr::null_mut(), st) },
        0
    );
    let recovered = cuda::Graph::capture(st, embed).unwrap();
    assert_replay(&recovered, [2, 0]);
    for propagate in [true, false] {
        let error = cuda::Graph::capture(st, || {
            embed()?;
            // Synchronizing a capturing stream invalidates the capture (900).
            // EndCapture then reports 901, even if the closure returns Ok.
            // SAFETY: st is a live stream created by setup.
            let code = unsafe { (api().cs1_stream_sync)(st) };
            assert_eq!(code, 900);
            if propagate {
                check(code, "invalidate capture")
            } else {
                Ok(())
            }
        })
        .err()
        .expect("synchronization must invalidate capture");
        let expected_code = if propagate { "(900)" } else { "(901)" };
        assert!(error.to_string().contains(expected_code), "{error}");

        // Retained-graph replay and download do not consume CUDA's last error.
        // Recapture must work on this same thread without clearing it here.
        assert_replay(&graph, [2, 1]);
        let recovered = cuda::Graph::capture(st, embed).unwrap();
        assert_replay(&recovered, [0, 2]);
    }
}

#[test]
#[ignore = "needs a GPU and CUA_S1_CUDA_LIB"]
fn fused_attention_gate_matches_separate_pass() {
    let st = setup();
    let dh = 256usize;
    for (hq, hk) in [(24usize, 4usize), (16, 4), (4, 4), (16, 1)] {
        for t in [1usize, 63, 64, 65, 139, 712, 2048] {
            let ldv = hk * dh + 16; // exercise a strided V buffer
            let q = to_device(&random(t * hq * dh, 1, 2.0), st);
            let k = to_device(&random(t * hk * dh, 2, 2.0), st);
            let v = to_device(&random(t * ldv, 3, 1.0), st);
            let n = t * hq * dh;
            let mut gates = random(n, 4, 12.0);
            // Saturated sigmoid, zero, and ordinary values in every output row.
            for row in gates.chunks_exact_mut(dh) {
                row[0] = bf16::from_f32(-40.0);
                row[1] = bf16::from_f32(40.0);
                row[2] = bf16::ZERO;
            }
            let gate = to_device(&gates, st);
            let separate = DeviceBuffer::new(n * 2).unwrap();
            let fused = DeviceBuffer::new(n * 2).unwrap();
            // SAFETY: all buffers have complete rows of the widths above, with
            // disjoint output and gate allocations, and use the same stream.
            unsafe {
                check(
                    (api().cs1_attention)(
                        q.at(0),
                        k.at(0),
                        v.at(0),
                        ldv as i32,
                        separate.at(0),
                        t as i32,
                        hq as i32,
                        hk as i32,
                        dh as i32,
                        0.0625,
                        st,
                    ),
                    "separate attention",
                )
                .unwrap();
                check(
                    (api().cs1_sigmoid_gate)(separate.at(0), gate.at(0), n, st),
                    "separate gate",
                )
                .unwrap();
                check(
                    (api().cs1_attention_gated)(
                        q.at(0),
                        k.at(0),
                        v.at(0),
                        ldv as i32,
                        gate.at(0),
                        fused.at(0),
                        t as i32,
                        hq as i32,
                        hk as i32,
                        dh as i32,
                        0.0625,
                        st,
                    ),
                    "fused attention gate",
                )
                .unwrap();
            }
            let want = from_device(&separate, n, st);
            let got = from_device(&fused, n, st);
            assert!(
                got.iter().all(|x| x.is_finite()),
                "non-finite result at t={t}"
            );
            assert_eq!(
                got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "fused gate changed BF16 output at t={t}, hq={hq}, hk={hk}"
            );
        }
    }
    // Empty work is valid without a gate buffer; nonempty work must have one.
    // SAFETY: these invalid/empty shapes return before any kernel is launched.
    unsafe {
        let null = std::ptr::null();
        assert_eq!(
            (api().cs1_attention_gated)(
                null,
                null,
                null,
                256,
                null,
                std::ptr::null_mut(),
                0,
                1,
                1,
                256,
                0.0625,
                st
            ),
            0
        );
        assert_ne!(
            (api().cs1_attention_gated)(
                null,
                null,
                null,
                256,
                null,
                std::ptr::null_mut(),
                1,
                1,
                1,
                256,
                0.0625,
                st
            ),
            0
        );
    }
}

#[test]
#[ignore = "needs a GPU and CUA_S1_CUDA_LIB"]
fn flash_attention_matches_float64_reference() {
    check_flash_attention_reference(false);
}

#[test]
#[ignore = "needs a GPU and CUA_S1_CUDA_LIB with bidirectional attention"]
fn bidirectional_attention_reads_future_keys_after_shared_suffix_refactor() {
    check_flash_attention_reference(true);
}

#[test]
#[ignore = "needs a GPU and CUA_S1_CUDA_LIB with prefix-bidirectional attention"]
fn prefix_bidirectional_attention_matches_dense_block_mask() {
    let st = setup();
    let op = api().attention_gated_prefix_bidirectional().unwrap();
    for (t, state, hq, hk) in [
        (2, 1, 1, 1),
        (65, 31, 4, 1),
        (129, 63, 6, 2),
        (137, 65, 24, 4),
        (257, 129, 4, 2),
    ] {
        let dh = 256;
        let ldv = hk * dh + 8; // strided, not a separately packed V matrix
        let qh = random(t * hq * dh, 71, 0.5);
        let kh = random(t * hk * dh, 72, 0.5);
        let vh = random(t * ldv, 73, 1.0);
        let gh = random(t * hq * dh, 74, 1.0);
        let q = to_device(&qh, st);
        let k = to_device(&kh, st);
        let v = to_device(&vh, st);
        let gate = to_device(&gh, st);
        let out = DeviceBuffer::new(t * hq * dh * 2).unwrap();
        // SAFETY: all buffers contain complete unpadded rows, state is strictly
        // inside the row, and the stream owns the complete sequence of launches.
        unsafe {
            check(
                op(
                    q.at(0),
                    k.at(0),
                    v.at(0),
                    ldv as i32,
                    gate.at(0),
                    out.at(0),
                    t as i32,
                    state as i32,
                    hq as i32,
                    hk as i32,
                    dh as i32,
                    0.0625,
                    st,
                ),
                "prefix bidirectional",
            )
            .unwrap();
        }
        let got = from_device(&out, t * hq * dh, st);
        let mut worst = 0.0f64;
        for row in 0..t {
            let keys = if row < state { state } else { t };
            for head in 0..hq {
                let group = head / (hq / hk);
                let scores: Vec<f64> = (0..keys)
                    .map(|key| {
                        (0..dh)
                            .map(|d| {
                                qh[(row * hq + head) * dh + d].to_f64()
                                    * kh[(key * hk + group) * dh + d].to_f64()
                            })
                            .sum::<f64>()
                            * 0.0625
                    })
                    .collect();
                let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let weights: Vec<f64> = scores.iter().map(|x| (x - max).exp()).collect();
                let sum: f64 = weights.iter().sum();
                let want: Vec<f64> = (0..dh)
                    .map(|d| {
                        let a = (0..keys)
                            .map(|key| weights[key] * vh[key * ldv + group * dh + d].to_f64())
                            .sum::<f64>()
                            / sum;
                        let gate = gh[(row * hq + head) * dh + d].to_f32();
                        // Existing gated attention rounds attention and sigmoid to
                        // BF16 independently before the final BF16 multiplication.
                        bf16::from_f32(
                            bf16::from_f64(a).to_f32()
                                * bf16::from_f32(1.0 / (1.0 + (-gate).exp())).to_f32(),
                        )
                        .to_f64()
                    })
                    .collect();
                let scale = want.iter().map(|x| x.abs()).fold(1e-3f64, f64::max);
                for (d, expected) in want.iter().enumerate() {
                    let actual = got[(row * hq + head) * dh + d] as f64;
                    assert!(actual.is_finite());
                    worst = worst.max((actual - expected).abs() / scale);
                }
            }
        }
        eprintln!("prefix-bidir T={t}, state={state}, heads={hq}/{hk}: {worst:.6e}");
        assert!(worst < 1.6e-2, "dense block mask mismatch: {worst}");
    }
    // Invalid geometry and semantic boundaries are rejected before dereference.
    let valid = to_device(&vec![bf16::ZERO; 65 * 6 * 256], st);
    let output = DeviceBuffer::new(65 * 6 * 256 * 2).unwrap();
    for (t, state, hq, hk, dh, ldv) in [
        (0, 0, 1, 1, 256, 256),
        (65, 0, 1, 1, 256, 256),
        (65, 65, 1, 1, 256, 256),
        (65, -1, 1, 1, 256, 256),
        (65, 66, 1, 1, 256, 256),
        (65, 31, 3, 2, 256, 512),
        (65, 31, 1, 1, 128, 256),
        (65, 31, 1, 1, 256, 255),
        (65, 31, 4, 2, 256, 256),
        (65, 31, 0, 1, 256, 256),
        (65, 31, 1, 0, 256, 256),
    ] {
        // SAFETY: every tuple is invalid and must return before accessing pointers.
        let code = unsafe {
            op(
                valid.at(0),
                valid.at(0),
                valid.at(0),
                ldv,
                valid.at(0),
                output.at(0),
                t,
                state,
                hq,
                hk,
                dh,
                0.0625,
                st,
            )
        };
        assert_ne!(code, 0, "accepted invalid prefix-bidir geometry");
    }
    for missing in 0..5 {
        let mut pointers = [valid.at(0); 5];
        pointers[4] = output.at(0);
        pointers[missing] = std::ptr::null_mut();
        // SAFETY: otherwise valid geometry must reject each missing buffer.
        let code = unsafe {
            op(
                pointers[0],
                pointers[1],
                pointers[2],
                256,
                pointers[3],
                pointers[4],
                65,
                31,
                1,
                1,
                256,
                0.0625,
                st,
            )
        };
        assert_ne!(code, 0, "accepted null buffer {missing}");
    }
    cuda::synchronize(st).unwrap();
}

#[test]
#[ignore = "needs a GPU and CUA_S1_CUDA_LIB with prefix-bidirectional attention"]
fn prefix_bidirectional_two_layers_isolate_state_from_question() {
    let st = setup();
    let op = api().attention_gated_prefix_bidirectional().unwrap();
    for (t, state) in [(3, 1), (65, 63), (129, 65)] {
        let n = t * 256;
        let zero = to_device(&vec![bf16::ZERO; n], st);
        let original: Vec<bf16> = (0..n)
            .map(|i| bf16::from_f32((i / 256) as f32 / 16.0))
            .collect();
        let run = |values: &[bf16]| {
            let v = to_device(values, st);
            let out = DeviceBuffer::new(n * 2).unwrap();
            let second = DeviceBuffer::new(n * 2).unwrap();
            // SAFETY: two sequential layers share only immutable zero Q/K/gates;
            // each V input and output is a separate, correctly sized allocation.
            unsafe {
                for (input, output) in [(v.at(0), out.at(0)), (out.at(0), second.at(0))] {
                    check(
                        op(
                            zero.at(0),
                            zero.at(0),
                            input,
                            256,
                            zero.at(0),
                            output,
                            t as i32,
                            state as i32,
                            1,
                            1,
                            256,
                            0.0625,
                            st,
                        ),
                        "two-layer prefix mask",
                    )
                    .unwrap();
                }
            }
            from_device(&second, n, st)
        };
        let ordinary = run(&original);
        let mut question = original.clone();
        question[state * 256..].fill(bf16::from_f32(32.0));
        let changed_question = run(&question);
        assert_eq!(
            ordinary[..state * 256],
            changed_question[..state * 256],
            "question leaked into state"
        );
        assert_ne!(ordinary[state * 256..], changed_question[state * 256..]);
        let mut future_state = original.clone();
        future_state[(state - 1) * 256..state * 256].fill(bf16::from_f32(16.0));
        let changed_state = run(&future_state);
        assert_ne!(
            ordinary[..256],
            changed_state[..256],
            "state incorrectly used a causal mask"
        );
        // A subsequent differently sized row must not consume an earlier row.
        assert_eq!(ordinary, run(&original));
    }
    cuda::synchronize(st).unwrap();
}

fn check_flash_attention_reference(bidirectional: bool) {
    let st = setup();
    let (hq, hk, dh) = (16usize, 4usize, 256usize);
    for (t, amp) in [
        (1, 8.0),
        (63, 8.0),
        (65, 0.5),
        (139, 2.0),
        (700, 8.0),
        (2048, 0.5),
    ] {
        let (qh, kh) = (random(t * hq * dh, 1, amp), random(t * hk * dh, 2, amp));
        // v is read in place from the q|k|v projection output, rows of 10240 as in the model
        let (ldv, v_at) = (10240usize, (hq * 2 + hk) * dh);
        let qkvh = random(t * ldv, 3, 1.0);
        let (q, k, qkv) = (to_device(&qh, st), to_device(&kh, st), to_device(&qkvh, st));
        let out = DeviceBuffer::new(t * hq * dh * 2).unwrap();
        // Zero gates multiply the bidirectional result by sigmoid(0) = 0.5.
        // The separate oracle checks future keys after factoring the shared body.
        let gate = if bidirectional {
            Some(to_device(&vec![bf16::ZERO; t * hq * dh], st))
        } else {
            None
        };
        // SAFETY: every buffer holds t rows of the given widths.
        let code = unsafe {
            if let Some(gate) = &gate {
                (api().attention_gated_bidirectional().unwrap())(
                    q.at(0),
                    k.at(0),
                    qkv.at(v_at * 2),
                    ldv as i32,
                    gate.at(0),
                    out.at(0),
                    t as i32,
                    hq as i32,
                    hk as i32,
                    dh as i32,
                    0.0625,
                    st,
                )
            } else {
                (api().cs1_attention)(
                    q.at(0),
                    k.at(0),
                    qkv.at(v_at * 2),
                    ldv as i32,
                    out.at(0),
                    t as i32,
                    hq as i32,
                    hk as i32,
                    dh as i32,
                    0.0625,
                    st,
                )
            }
        };
        check(code, "attention").unwrap();
        let got = from_device(&out, t * hq * dh, st);
        assert!(
            got.iter().all(|x| x.is_finite()),
            "non-finite output at t = {t}"
        );
        // about 64 query rows per length, each against the selected attention mask in float64;
        // per (row, head): the largest difference over the largest magnitude
        let mut worst = 0f64;
        for i in (0..t).step_by(t.div_ceil(64)).chain([t - 1]) {
            for h in 0..hq {
                let g = h / (hq / hk);
                let qi = &qh[(i * hq + h) * dh..][..dh];
                let keys = if bidirectional { t } else { i + 1 };
                let s: Vec<f64> = (0..keys)
                    .map(|j| {
                        let kj = &kh[(j * hk + g) * dh..][..dh];
                        qi.iter()
                            .zip(kj)
                            .map(|(a, b)| a.to_f64() * b.to_f64())
                            .sum::<f64>()
                            * 0.0625
                    })
                    .collect();
                let m = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let w: Vec<f64> = s.iter().map(|x| (x - m).exp()).collect();
                let z: f64 = w.iter().sum();
                let want: Vec<f64> = (0..dh)
                    .map(|d| {
                        (0..keys)
                            .map(|j| w[j] * qkvh[j * ldv + v_at + g * dh + d].to_f64())
                            .sum::<f64>()
                            / z
                            * if bidirectional { 0.5 } else { 1.0 }
                    })
                    .collect();
                let row = &got[(i * hq + h) * dh..][..dh];
                let diff = row
                    .iter()
                    .zip(&want)
                    .map(|(&x, y)| (x as f64 - y).abs())
                    .fold(0f64, f64::max);
                worst = worst.max(diff / want.iter().map(|y| y.abs()).fold(1e-3, f64::max));
            }
        }
        eprintln!("attention t = {t}, amplitude {amp}: largest relative difference {worst:.2e}");
        assert!(worst < 1.6e-2, "t = {t}: {worst}");
    }
}

#[test]
#[ignore = "needs a GPU and CUA_S1_CUDA_LIB with vision v2 symbols"]
fn vision_v2_head_dim72_position_and_rope_match_rounded_reference() {
    let st = setup();
    let v2 = api().vision_v2().unwrap();
    let (hidden, dh) = (1152usize, 72usize);
    let table = random(32 * hidden, 11, 0.5);
    let table_device = to_device(&table, st);
    for n in [1usize, 3, 65] {
        let input = random(n * hidden, 12, 1.0);
        let indices: Vec<i32> = (0..n * 4).map(|i| ((i * 7 + 3) % 32) as i32).collect();
        let weights: Vec<f32> = [0.125, 0.375, 0.25, 0.25].repeat(n);
        let index_bytes: Vec<u8> = indices.iter().flat_map(|v| v.to_le_bytes()).collect();
        let index_device = DeviceBuffer::new(index_bytes.len()).unwrap();
        let weight_device = f32_to_device(&weights, st);
        let positioned = to_device(&input, st);
        // SAFETY: n complete hidden-width rows, four in-range table indices and
        // weights per token, and immutable table/index buffers on this stream.
        unsafe {
            cuda::upload(index_device.at(0), &index_bytes, st).unwrap();
            check(
                (v2.position)(
                    positioned.at(0),
                    table_device.at(0),
                    index_device.at(0).cast(),
                    weight_device.at(0).cast(),
                    n as i32,
                    hidden as i32,
                    st,
                ),
                "vision v2 positions",
            )
            .unwrap();
        }
        let actual = from_device(&positioned, n * hidden, st);
        for token in 0..n {
            for channel in 0..hidden {
                let mut position = 0f32;
                for corner in 0..4 {
                    let index = token * 4 + corner;
                    position +=
                        table[indices[index] as usize * hidden + channel].to_f32() * weights[index];
                }
                let expected = bf16::from_f32(
                    input[token * hidden + channel].to_f32() + bf16::from_f32(position).to_f32(),
                );
                assert_eq!(
                    actual[token * hidden + channel].to_bits(),
                    expected.to_f32().to_bits(),
                    "position n={n}, token={token}, channel={channel}"
                );
            }
        }

        let qkv = random(n * hidden * 3, 13, 2.0);
        let angles: Vec<f32> = (0..n * dh / 2).map(|i| i as f32 * 0.03125).collect();
        let cos: Vec<f32> = angles.iter().map(|v| v.cos()).collect();
        let sin: Vec<f32> = angles.iter().map(|v| v.sin()).collect();
        let qkv_device = to_device(&qkv, st);
        let cos_device = f32_to_device(&cos, st);
        let sin_device = f32_to_device(&sin, st);
        let q = DeviceBuffer::new(n * hidden * 2).unwrap();
        let k = DeviceBuffer::new(n * hidden * 2).unwrap();
        // SAFETY: QKV has n interleaved 3*hidden rows, the FP32 tables have
        // n*(dh/2) entries, and Q/K have n*hidden disjoint BF16 entries.
        unsafe {
            check(
                (v2.rope)(
                    qkv_device.at(0),
                    cos_device.at(0).cast(),
                    sin_device.at(0).cast(),
                    q.at(0),
                    k.at(0),
                    n as i32,
                    hidden as i32,
                    dh as i32,
                    st,
                ),
                "vision v2 rotary",
            )
            .unwrap();
        }
        for (part, buffer) in [(0, &q), (1, &k)] {
            let actual = from_device(buffer, n * hidden, st);
            for token in 0..n {
                for channel in 0..hidden {
                    let d = channel % dh;
                    let half = dh / 2;
                    let partner = if d < half {
                        channel + half
                    } else {
                        channel - half
                    };
                    let sign = if d < half { -1.0 } else { 1.0 };
                    let offset = token * hidden * 3 + part * hidden;
                    let angle = token * half + d % half;
                    let expected = bf16::from_f32(
                        qkv[offset + channel].to_f32() * cos[angle]
                            + sign * qkv[offset + partner].to_f32() * sin[angle],
                    );
                    assert_eq!(
                        actual[token * hidden + channel].to_bits(),
                        expected.to_f32().to_bits(),
                        "rope n={n}, part={part}, token={token}, channel={channel}"
                    );
                }
            }
        }
    }
    // SAFETY: every operation/download above completed before stream retirement.
    check(
        unsafe { (api().cs1_stream_destroy)(st) },
        "destroy vision test stream",
    )
    .unwrap();
}

#[test]
#[ignore = "needs a GPU and CUA_S1_CUDA_LIB with vision v2 symbols"]
fn vision_v2_head_dim72_padding_attention_and_unpack() {
    let st = setup();
    let v2 = api().vision_v2().unwrap();
    let (heads, dh, padded_dh) = (16usize, 72usize, 80usize);
    let hidden = heads * dh;
    for (n, amplitude) in [(1usize, 8.0), (63, 2.0), (64, 0.5), (65, 0.5), (139, 2.0)] {
        let q = random(n * hidden, 21, amplitude);
        let k = random(n * hidden, 22, amplitude);
        let qkv = random(n * hidden * 3, 23, 1.0);
        let q_device = to_device(&q, st);
        let k_device = to_device(&k, st);
        let qkv_device = to_device(&qkv, st);
        let output = DeviceBuffer::new(n * hidden * 2).unwrap();
        let count = n * heads * padded_dh;
        // Nonzero initial contents expose missing zero writes to padded columns.
        let workspace = to_device(&vec![bf16::from_f32(9.0); count * 4], st);
        // SAFETY: Q/K are compact, V starts at the third slice of each 3*hidden
        // QKV row, and workspace contains four n*heads*80 BF16 buffers.
        unsafe {
            check(
                (v2.attention)(
                    q_device.at(0),
                    k_device.at(0),
                    qkv_device.at(hidden * 2 * 2),
                    output.at(0),
                    n as i32,
                    heads as i32,
                    dh as i32,
                    workspace.at(0),
                    st,
                ),
                "vision v2 attention",
            )
            .unwrap();
        }
        let actual = from_device(&output, n * hidden, st);
        let padded = from_device(&workspace, count * 4, st);
        assert!(actual.iter().all(|v| v.is_finite()));
        for token in 0..n {
            for head in 0..heads {
                for d in 0..padded_dh {
                    let offset = (token * heads + head) * padded_dh + d;
                    for (part, source) in [(0, &q), (1, &k), (2, &qkv)] {
                        let expected = if d < dh {
                            let index = if part == 2 {
                                token * hidden * 3 + hidden * 2 + head * dh + d
                            } else {
                                (token * heads + head) * dh + d
                            };
                            source[index].to_f32()
                        } else {
                            0.0
                        };
                        assert_eq!(padded[part * count + offset].to_bits(), expected.to_bits());
                    }
                    if d < dh {
                        assert_eq!(
                            actual[(token * heads + head) * dh + d].to_bits(),
                            padded[3 * count + offset].to_bits(),
                            "unpack n={n}, token={token}, head={head}, d={d}"
                        );
                    }
                }
            }
        }
        let mut worst = 0f64;
        // Vision attention is noncausal. Keep the existing FlashAttention test's
        // per-row relative error metric and 1.6e-2 budget, including tail rows.
        for row in (0..n).step_by(n.div_ceil(64)).chain([n - 1]) {
            for head in 0..heads {
                let query = &q[(row * heads + head) * dh..][..dh];
                let scores: Vec<f64> = (0..n)
                    .map(|token| {
                        query
                            .iter()
                            .zip(&k[(token * heads + head) * dh..][..dh])
                            .map(|(q, k)| q.to_f64() * k.to_f64())
                            .sum::<f64>()
                            / (dh as f64).sqrt()
                    })
                    .collect();
                let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let weights: Vec<f64> = scores.iter().map(|v| (v - max).exp()).collect();
                let sum: f64 = weights.iter().sum();
                let reference: Vec<f64> = (0..dh)
                    .map(|d| {
                        (0..n)
                            .map(|token| {
                                weights[token]
                                    * qkv[token * hidden * 3 + hidden * 2 + head * dh + d].to_f64()
                            })
                            .sum::<f64>()
                            / sum
                    })
                    .collect();
                let difference = actual[(row * heads + head) * dh..][..dh]
                    .iter()
                    .zip(&reference)
                    .map(|(got, want)| (*got as f64 - want).abs())
                    .fold(0f64, f64::max);
                let scale = reference.iter().map(|v| v.abs()).fold(1e-3, f64::max);
                worst = worst.max(difference / scale);
            }
        }
        eprintln!("vision v2 dh=72 n={n}: largest relative difference {worst:.2e}");
        assert!(worst < 1.6e-2, "n={n}: {worst}");
    }
    // SAFETY: every operation/download above completed before stream retirement.
    check(
        unsafe { (api().cs1_stream_destroy)(st) },
        "destroy vision test stream",
    )
    .unwrap();
}

/// Transformers' torch_recurrent_gated_delta_rule in float64, one token at a time,
/// with the L2 norms of q and k and q scaled by K^-1/2.
#[allow(clippy::too_many_arguments)]
fn gated_delta_reference(
    q: &[bf16],
    k: &[bf16],
    v: &[bf16],
    g: &[f32],
    beta: &[bf16],
    t: usize,
    h: usize,
    hk: usize,
    d: usize,
) -> Vec<f64> {
    let mut out = vec![0f64; t * h * d];
    for head in 0..h {
        let kh = head / (h / hk);
        let mut s = vec![0f64; d * d]; // [K][V]
        for tok in 0..t {
            let norm = |x: &[bf16]| {
                let x: Vec<f64> = x.iter().map(|v| v.to_f64()).collect();
                let inv = 1.0 / (x.iter().map(|v| v * v).sum::<f64>() + 1e-6).sqrt();
                x.into_iter().map(|v| v * inv).collect::<Vec<f64>>()
            };
            let qv: Vec<f64> = norm(&q[(tok * hk + kh) * d..][..d])
                .into_iter()
                .map(|x| x / (d as f64).sqrt())
                .collect();
            let kv = norm(&k[(tok * hk + kh) * d..][..d]);
            let vv: Vec<f64> = v[(tok * h + head) * d..][..d]
                .iter()
                .map(|x| x.to_f64())
                .collect();
            let decay = (g[tok * h + head] as f64).exp();
            let b = beta[tok * h + head].to_f64();
            s.iter_mut().for_each(|x| *x *= decay);
            for j in 0..d {
                let mem: f64 = (0..d).map(|i| kv[i] * s[i * d + j]).sum();
                let delta = (vv[j] - mem) * b;
                for i in 0..d {
                    s[i * d + j] += kv[i] * delta;
                }
            }
            for j in 0..d {
                out[(tok * h + head) * d + j] = (0..d).map(|i| qv[i] * s[i * d + j]).sum();
            }
        }
    }
    out
}

#[test]
#[ignore = "needs a GPU and CUA_S1_CUDA_LIB"]
fn gated_delta_rule_matches_recurrent_reference() {
    let st = setup();
    let d = 128usize;
    // Tile/chunk boundaries, weak decay, grouped heads, and near-zero q/k.
    // Keep the float64 recurrent reference and its tolerance.
    for (t, h, hk, decay_scale, qk_amp) in [
        (1usize, 4usize, 2usize, 1.0f32, 1.0f32),
        (16, 4, 2, 1.0, 1.0),
        (17, 4, 2, 1.0, 1.0),
        (32, 4, 2, 1.0, 1.0),
        (33, 4, 2, 1.0, 1.0),
        (63, 4, 2, 1.0, 1.0),
        (64, 4, 2, 1.0, 1.0),
        (65, 4, 2, 1.0, 1.0),
        (107, 4, 2, 1.0, 1.0),
        (127, 4, 2, 1.0, 1.0),
        (128, 4, 2, 1.0, 1.0),
        (129, 4, 2, 1.0, 1.0),
        (150, 4, 2, 1.0, 1.0),
        (107, 4, 2, 0.01, 1.0),
        (936, 4, 2, 0.01, 1.0),
        (936, 6, 2, 0.01, 1.0),
        (3399, 3, 1, 0.01, 1.0),
        (65, 4, 2, 0.01, 1e-9),
        (65, 4, 2, 0.01, 1e-18),
        (65, 4, 2, 0.01, 0.0),
    ] {
        // q close to k, so that q.k and the outputs are of order one as in the model
        let k = random(t * hk * d, 12, qk_amp);
        let q: Vec<bf16> = k
            .iter()
            .zip(random(t * hk * d, 11, qk_amp))
            .map(|(k, n)| bf16::from_f32(0.8 * k.to_f32() + 0.2 * n.to_f32()))
            .collect();
        let v = random(t * h * d, 13, 1.0);
        // log decays in (-2, 0) and learning rates in (0, 1), as sigmoid and -exp * softplus give
        let g: Vec<f32> = random(t * h, 14, 1.0)
            .iter()
            .map(|x| (x.to_f32() - 1.0) * decay_scale)
            .collect();
        let beta: Vec<bf16> = random(t * h, 15, 0.5)
            .iter()
            .map(|x| bf16::from_f32(x.to_f32() + 0.5))
            .collect();
        let want = gated_delta_reference(&q, &k, &v, &g, &beta, t, h, hk, d);
        let (qd, kd, vd, gd, bd) = (
            to_device(&q, st),
            to_device(&k, st),
            to_device(&v, st),
            f32_to_device(&g, st),
            to_device(&beta, st),
        );
        let o = DeviceBuffer::new(t * h * d * 2).unwrap();
        // SAFETY: pure function of its arguments.
        let floats = unsafe { (api().cs1_gdn_workspace_floats)(t as i32, h as i32) };
        let ws = DeviceBuffer::new(floats * 4).unwrap();
        // SAFETY: every buffer holds t rows of the given widths, the workspace its size.
        unsafe {
            check(
                (api().cs1_gdn_prefill)(
                    qd.at(0),
                    kd.at(0),
                    vd.at(0),
                    gd.at(0).cast::<f32>(),
                    bd.at(0),
                    o.at(0),
                    ws.at(0).cast::<f32>(),
                    t as i32,
                    h as i32,
                    hk as i32,
                    (d as f32).powf(-0.5),
                    st,
                ),
                "gdn prefill",
            )
            .unwrap();
        }
        let got = from_device(&o, t * h * d, st);
        assert!(
            got.iter().all(|x| x.is_finite()),
            "non-finite GDN at t = {t}"
        );
        let scale = want.iter().fold(0f64, |m, x| m.max(x.abs()));
        let worst = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (*a as f64 - b).abs())
            .fold(0f64, f64::max);
        eprintln!(
            "gated delta t = {t}, amplitude {qk_amp}: largest difference {worst:.2e}, largest |reference| {scale:.2e}"
        );
        assert!(worst <= 2e-2 * scale, "t = {t}: {worst} vs scale {scale}");
    }
}

fn f32_from_device(buf: &DeviceBuffer, n: usize, st: Stream) -> Vec<f32> {
    let mut bytes = vec![0u8; n * 4];
    // SAFETY: the buffer holds n float32 values.
    unsafe { cuda::download(&mut bytes, buf.at(0), st).unwrap() };
    let (quad, _) = bytes.as_chunks::<4>();
    quad.iter().map(|&b| f32::from_le_bytes(b)).collect()
}

#[test]
#[ignore = "needs a GPU, CUA_S1_CUDA_LIB, and a multimodal QWEN3_5_CHECKPOINT"]
fn prefix_state_rejects_uncaptured_foreign_and_oversized_prompts() {
    use omni_qwen3_5_native::inputs::MultimodalInput;
    use omni_qwen3_5_native::model::Model;

    let library = PathBuf::from(std::env::var_os("CUA_S1_CUDA_LIB").expect("set CUA_S1_CUDA_LIB"));
    let checkpoint =
        PathBuf::from(std::env::var_os("QWEN3_5_CHECKPOINT").expect("set QWEN3_5_CHECKPOINT"));
    let mut first = Model::load(&checkpoint, &library).unwrap();
    for len in [(first.cfg.max_positions / 64 + 1) * 64, usize::MAX & !63] {
        let error = first.alloc_prefix(len).err().expect("oversized prefix");
        assert!(error.to_string().contains("exceeds the configured maximum"));
    }
    let mut state = first.alloc_prefix(64).unwrap();
    let ids = vec![0u32; state.token_count()];
    let positions: Vec<i64> = (0..state.token_count() as i64).collect();
    let input = MultimodalInput {
        token_ids: &ids,
        image_token_indices: &[],
        image_embeddings: &[],
        position_ids: [&positions; 3],
    };
    let error = first
        .forward_multimodal_continue(&input, &state)
        .unwrap_err();
    assert!(error.to_string().contains("has not completed capture"));

    first
        .forward_multimodal_capture(&input, &mut state)
        .unwrap();
    // The suffix fits by itself; the cached prefix pushes the full prompt over
    // the limit. Reject it before allocating scratch or submitting CUDA work.
    let suffix_ids = vec![0u32; first.cfg.max_positions];
    let suffix_positions = vec![0i64; suffix_ids.len()];
    let suffix = MultimodalInput {
        token_ids: &suffix_ids,
        image_token_indices: &[],
        image_embeddings: &[],
        position_ids: [&suffix_positions; 3],
    };
    let error = first
        .forward_multimodal_continue(&suffix, &state)
        .unwrap_err();
    assert!(error.to_string().contains("cached prompt exceeds"));

    // Retain only the prefix while replacing the model; never hold two sets of
    // checkpoint weights on the GPU. The old identity must remain distinct.
    drop(first);
    let mut second = Model::load(&checkpoint, &library).unwrap();
    let error = second
        .forward_multimodal_capture(&input, &mut state)
        .unwrap_err();
    assert!(error.to_string().contains("different model instance"));
    let error = second
        .forward_multimodal_continue(&input, &state)
        .unwrap_err();
    assert!(error.to_string().contains("different model instance"));
}

#[test]
#[ignore = "needs a GPU and CUA_S1_CUDA_LIB"]
fn gdn_empty_window_captures_state_copy_and_zero_initial_state() {
    let st = setup();
    let h = 2usize;
    let n = h * 128 * 128;
    let state = f32_to_device(&vec![1.0; n], st);
    let output = f32_to_device(&vec![2.0; n], st);
    let empty_window = |input: *const std::ffi::c_void| {
        // SAFETY: T=0 touches only the optional input and output state buffers,
        // both sized [H,128,128] FP32; token and workspace pointers are unused.
        unsafe {
            check(
                (api().cs1_gdn_prefill_x)(
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    0,
                    h as i32,
                    1,
                    1.0,
                    input,
                    output.at(0),
                    st,
                ),
                "empty gdn window",
            )
        }
    };
    let copy = cuda::Graph::capture(st, || empty_window(state.at(0))).unwrap();
    let updated: Vec<u8> = vec![3.0f32; n]
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    // Change the source after capture: a default-stream copy during capture
    // cannot substitute for the copy that must execute on every graph launch.
    // SAFETY: state holds exactly n float32 values.
    unsafe { cuda::upload(state.at(0), &updated, st).unwrap() };
    copy.launch(st).unwrap();
    assert_eq!(f32_from_device(&output, n, st), vec![3.0; n]);

    let zero = cuda::Graph::capture(st, || empty_window(std::ptr::null())).unwrap();
    // SAFETY: output holds exactly n float32 values; poison it after capture.
    unsafe { cuda::upload(output.at(0), &updated, st).unwrap() };
    zero.launch(st).unwrap();
    assert_eq!(f32_from_device(&output, n, st), vec![0.0; n]);
}

#[test]
#[ignore = "needs a GPU and CUA_S1_CUDA_LIB"]
fn device_copy_helpers_roundtrip() {
    let st = setup();
    // copy_dd keeps every bit (odd size exercises plain memcpy).
    let a = to_device(&random(4099, 1, 2.0), st);
    let b = DeviceBuffer::new(4099 * 2).unwrap();
    // SAFETY: same size, non-overlapping device allocations.
    unsafe { cuda::copy_dd(b.at(0), a.at(0), 4099 * 2, st).unwrap() };
    assert_eq!(from_device(&a, 4099, st), from_device(&b, 4099, st));
    // copy2d copies width-sized windows out of pitched rows.
    let (rows, ld, w) = (5usize, 300usize, 256usize);
    let src = to_device(&random(rows * ld, 2, 1.0), st);
    let dst = DeviceBuffer::new(rows * w * 2).unwrap();
    // SAFETY: dst holds rows of w, src rows of ld.
    unsafe {
        cuda::copy2d(dst.at(0), w * 2, src.at(0), ld * 2, w * 2, rows, st).unwrap();
    }
    let full = from_device(&src, rows * ld, st);
    let want: Vec<f32> = full
        .chunks_exact(ld)
        .flat_map(|r| &r[..w])
        .copied()
        .collect();
    assert_eq!(from_device(&dst, rows * w, st), want);
}

#[test]
#[ignore = "needs a GPU and CUA_S1_CUDA_LIB"]
fn gdn_conv_continuation_uses_cached_history() {
    let st = setup();
    let prefix = 64usize;
    // Decider2B uses sixteen key/value heads; preserve the 27B control too.
    for (key_dim, value_dim, heads) in [(2048usize, 2048usize, 16usize), (2048, 6144, 48)] {
        let channels = 2 * key_dim + value_dim;
        let ld = channels + value_dim + 2 * heads;
        let weights = to_device(&vec![bf16::from_f32(0.25); channels * 4], st);
        let conv = |source: &DeviceBuffer, start: usize, rows: usize| {
            let q = DeviceBuffer::new(rows * key_dim * 2).unwrap();
            let k = DeviceBuffer::new(rows * key_dim * 2).unwrap();
            let v = DeviceBuffer::new(rows * value_dim * 2).unwrap();
            // SAFETY: source contains start + rows complete pitched rows; outputs
            // contain rows of the corresponding Q/K/V widths.
            unsafe {
                check(
                    (api().cs1_gdn_conv)(
                        source.at(start * ld * 2),
                        ld as i32,
                        weights.at(0),
                        q.at(0),
                        k.at(0),
                        v.at(0),
                        rows as i32,
                        key_dim as i32,
                        value_dim as i32,
                        st,
                    ),
                    "gdn conv continuation",
                )
                .unwrap();
            }
            [
                from_device(&q, rows * key_dim, st),
                from_device(&k, rows * key_dim, st),
                from_device(&v, rows * value_dim, st),
            ]
        };
        for rows in [1usize, 2, 3, 4, 65] {
            let total = prefix + rows;
            // Positive inputs and taps make omission of any history row observable.
            let projection: Vec<bf16> = random(total * ld, 37, 0.5)
                .iter()
                .map(|x| bf16::from_f32(x.to_f32().abs() + 0.25))
                .collect();
            let source = to_device(&projection, st);
            let full = conv(&source, 0, total);
            let tail = DeviceBuffer::new(3 * ld * 2).unwrap();
            let window = DeviceBuffer::new((rows + 3) * ld * 2).unwrap();
            // SAFETY: capture three prefix rows, restore them ahead of the suffix,
            // and copy the suffix into the remaining non-overlapping window rows.
            unsafe {
                cuda::copy_dd(tail.at(0), source.at((prefix - 3) * ld * 2), 3 * ld * 2, st)
                    .unwrap();
                cuda::copy_dd(window.at(0), tail.at(0), 3 * ld * 2, st).unwrap();
                cuda::copy_dd(
                    window.at(3 * ld * 2),
                    source.at(prefix * ld * 2),
                    rows * ld * 2,
                    st,
                )
                .unwrap();
            }
            let restored = conv(&window, 0, rows + 3);
            let missing_history = conv(&window, 3, rows);
            for (i, width) in [key_dim, key_dim, value_dim].into_iter().enumerate() {
                let expected = &full[i][prefix * width..];
                assert_eq!(
                    &restored[i][3 * width..],
                    expected,
                    "cached conv history diverges for output {i}, suffix rows={rows}"
                );
                assert_ne!(
                    &missing_history[i][..rows.min(3) * width],
                    &expected[..rows.min(3) * width],
                    "fixture must detect the old suffix-only conv call"
                );
            }
        }
    }
}

#[test]
#[ignore = "needs a GPU and CUA_S1_CUDA_LIB"]
fn windowed_attention_matches_full_pass_bit_for_bit() {
    let st = setup();
    // Canonical window indexing covers Decider2B and the existing 27B shape.
    for (hq, hk, dh) in [(8usize, 2usize, 256usize), (24, 4, 256)] {
        for (t, bases) in [
            (139usize, vec![64usize]),
            (712, vec![64, 128]),
            (972, vec![64, 896]),
            (2048, vec![64, 1024]),
        ] {
            // gated path with a strided V buffer, exactly the model's shape
            let ldv = hk * dh + 16;
            let q = to_device(&random(t * hq * dh, 1, 2.0), st);
            let k = to_device(&random(t * hk * dh, 2, 2.0), st);
            let v = to_device(&random(t * ldv, 3, 1.0), st);
            let gate = to_device(&random(t * hq * dh, 4, 3.0), st);
            let full = DeviceBuffer::new(t * hq * dh * 2).unwrap();
            // SAFETY: every buffer has complete rows of the shapes above.
            unsafe {
                check(
                    (api().cs1_attention_gated)(
                        q.at(0),
                        k.at(0),
                        v.at(0),
                        ldv as i32,
                        gate.at(0),
                        full.at(0),
                        t as i32,
                        hq as i32,
                        hk as i32,
                        dh as i32,
                        0.0625,
                        st,
                    ),
                    "full pass",
                )
                .unwrap();
            }
            let full_rows = from_device(&full, t * hq * dh, st);
            for qb in &bases {
                let win = DeviceBuffer::new(t * hq * dh * 2).unwrap();
                // SAFETY: the window reads the same buffers; rows < q_base stay unwritten.
                unsafe {
                    check(
                        (api().cs1_attention_gated_prefix)(
                            q.at(0),
                            k.at(0),
                            v.at(0),
                            ldv as i32,
                            gate.at(0),
                            win.at(0),
                            t as i32,
                            hq as i32,
                            hk as i32,
                            dh as i32,
                            0.0625,
                            *qb as i32,
                            st,
                        ),
                        "windowed pass",
                    )
                    .unwrap();
                }
                let win_rows = from_device(&win, t * hq * dh, st);
                let mut bad = 0usize;
                for row in *qb..t {
                    for e in 0..hq * dh {
                        if full_rows[row * hq * dh + e] != win_rows[row * hq * dh + e] {
                            bad += 1;
                        }
                    }
                }
                assert_eq!(bad, 0, "t = {t}, q_base = {qb}: {bad} values differ");
                eprintln!(
                    "windowed attention t = {t}, q_base = {qb}: rows >= q_base bitwise equal"
                );
            }
        }
    }
}

#[test]
#[ignore = "needs a GPU and CUA_S1_CUDA_LIB"]
fn gdn_prefill_two_phase_matches_one_shot_bit_for_bit() {
    let st = setup();
    let d = 128usize;
    for (t, h, hk, qk_amp, decay_scale) in [
        (107usize, 4usize, 2usize, 1.0f32, 1.0f32),
        (129, 16, 16, 0.01, 1.0),
        (936, 16, 16, 0.01, 1.0),
        (936, 4, 2, 0.01, 1.0),
        (3399, 3, 1, 0.01, 1.0),
        (65, 4, 2, 0.01, 1e-9),
    ] {
        let k = random(t * hk * d, 12, qk_amp);
        let q: Vec<bf16> = k
            .iter()
            .zip(random(t * hk * d, 11, qk_amp))
            .map(|(k, n)| bf16::from_f32(0.8 * k.to_f32() + 0.2 * n.to_f32()))
            .collect();
        let v = random(t * h * d, 13, 1.0);
        let g: Vec<f32> = random(t * h, 14, 1.0)
            .iter()
            .map(|x| (x.to_f32() - 1.0) * decay_scale)
            .collect();
        let beta: Vec<bf16> = random(t * h, 15, 0.5)
            .iter()
            .map(|x| bf16::from_f32(x.to_f32() + 0.5))
            .collect();
        let (qd, kd, vd, gd, bd) = (
            to_device(&q, st),
            to_device(&k, st),
            to_device(&v, st),
            f32_to_device(&g, st),
            to_device(&beta, st),
        );
        let floats = unsafe { (api().cs1_gdn_workspace_floats)(t as i32, h as i32) };
        let ws0 = DeviceBuffer::new(floats * 4).unwrap();
        let o_full = DeviceBuffer::new(t * h * d * 2).unwrap();
        // SAFETY: every buffer holds t rows of the widths above; workspace its size.
        unsafe {
            check(
                (api().cs1_gdn_prefill)(
                    qd.at(0),
                    kd.at(0),
                    vd.at(0),
                    gd.at(0).cast(),
                    bd.at(0),
                    o_full.at(0),
                    ws0.at(0).cast(),
                    t as i32,
                    h as i32,
                    hk as i32,
                    (d as f32).powf(-0.5),
                    st,
                ),
                "one-shot prefill",
            )
            .unwrap();
        }
        // phase 1 over rows [0, p) with the float32 state dump, phase 2 continues.
        let p = ((t as f64 * 0.6) as usize / 64 * 64).max(64);
        let state = DeviceBuffer::new(h * d * d * 4).unwrap();
        let o_p1 = DeviceBuffer::new(p * h * d * 2).unwrap();
        let ws1 =
            DeviceBuffer::new(unsafe { (api().cs1_gdn_workspace_floats)(p as i32, h as i32) } * 4)
                .unwrap();
        // SAFETY: the p-row prefix of the same inputs; the state buffer is [H][K][V] f32.
        unsafe {
            check(
                (api().cs1_gdn_prefill_x)(
                    qd.at(0),
                    kd.at(0),
                    vd.at(0),
                    gd.at(0).cast(),
                    bd.at(0),
                    o_p1.at(0),
                    ws1.at(0).cast(),
                    p as i32,
                    h as i32,
                    hk as i32,
                    (d as f32).powf(-0.5),
                    std::ptr::null(),
                    state.at(0).cast(),
                    st,
                ),
                "capture phase",
            )
            .unwrap();
        }
        let t2 = t - p;
        let o_p2 = DeviceBuffer::new(t2 * h * d * 2).unwrap();
        let ws2 =
            DeviceBuffer::new(unsafe { (api().cs1_gdn_workspace_floats)(t2 as i32, h as i32) } * 4)
                .unwrap();
        // SAFETY: the t2-row suffix of the same inputs; the captured state feeds it.
        unsafe {
            check(
                (api().cs1_gdn_prefill_x)(
                    qd.at(p * hk * d * 2),
                    kd.at(p * hk * d * 2),
                    vd.at(p * h * d * 2),
                    gd.at(p * h * 4).cast(),
                    bd.at(p * h * 2),
                    o_p2.at(0),
                    ws2.at(0).cast(),
                    t2 as i32,
                    h as i32,
                    hk as i32,
                    (d as f32).powf(-0.5),
                    state.at(0).cast_const(),
                    std::ptr::null_mut(),
                    st,
                ),
                "continuation phase",
            )
            .unwrap();
        }
        let full = from_device(&o_full, t * h * d, st);
        let first = from_device(&o_p1, p * h * d, st);
        let second = from_device(&o_p2, t2 * h * d, st);
        assert_eq!(first, full[..p * h * d], "capture rows diverge at t = {t}");
        assert_eq!(
            second,
            full[p * h * d..],
            "continuation rows diverge at t = {t}"
        );
        eprintln!("gdn two-phase t = {t}, split = {p}: both phases bitwise equal to one-shot");
        // capture-only, T = 0: the state passes through untouched.
        let passthru = DeviceBuffer::new(h * d * d * 4).unwrap();
        let empty = DeviceBuffer::new(4).unwrap();
        // SAFETY: T = 0 touches only the state buffers.
        unsafe {
            check(
                (api().cs1_gdn_prefill_x)(
                    empty.at(0),
                    empty.at(0),
                    empty.at(0),
                    empty.at(0).cast(),
                    empty.at(0),
                    empty.at(0),
                    empty.at(0).cast(),
                    0,
                    h as i32,
                    hk as i32,
                    1.0,
                    state.at(0).cast_const(),
                    passthru.at(0).cast(),
                    st,
                ),
                "state passthrough",
            )
            .unwrap();
        }
        assert_eq!(
            f32_from_device(&state, h * d * d, st),
            f32_from_device(&passthru, h * d * d, st),
            "T = 0 must copy the state through"
        );
    }
}

#[test]
#[ignore = "needs a GPU and CUA_S1_CUDA_LIB"]
fn fixed_gemm_rows_do_not_depend_on_m() {
    let st = setup();
    // Every projection of the 2B, 4B, 9B and 27B backbones as (N, K): the GDN input and
    // output, the attention input and output, and the MLP's gate|up and down.
    let shapes = [
        (8224usize, 2048usize),
        (2048, 2048),
        (5120, 2048),
        (12288, 2048),
        (2048, 6144),
        (12352, 2560),
        (2560, 4096),
        (10240, 2560),
        (18432, 2560),
        (2560, 9216),
        (12352, 4096),
        (4096, 4096),
        (10240, 4096),
        (24576, 4096),
        (4096, 12288),
        (16480, 5120),
        (5120, 6144),
        (14336, 5120),
        (34816, 5120),
        (5120, 17408),
    ];
    let max_m = 4096usize;
    // SAFETY: plain handle creation; checked for null below.
    let fixed = unsafe { (api().cs1_gemm_create_fixed)(32 << 20, 64) };
    assert!(!fixed.is_null());
    // SAFETY: a non-positive reference M is refused before anything is allocated.
    assert!(unsafe { (api().cs1_gemm_create_fixed)(32 << 20, 0) }.is_null());
    let nan = vec![0xffu8; max_m * 34816 * 2];
    for (i, (n, k)) in shapes.into_iter().enumerate() {
        let x = random(max_m * k, 70 + i as u64, 2.0);
        let w = random(n * k, 90 + i as u64, 0.05);
        let (xd, wd) = (to_device(&x, st), to_device(&w, st));
        let y = DeviceBuffer::new(max_m * n * 2).unwrap();
        // the bfloat16 output of m rows starting at input row `at`, over a NaN-filled buffer
        let rows = |at: usize, m: usize| {
            let mut out = vec![0u8; m * n * 2];
            // SAFETY: x holds max_m rows of k, w is [n, k], y has room for max_m rows of n,
            // and at + m <= max_m.
            unsafe {
                cuda::upload(y.at(0), &nan[..max_m * n * 2], st).unwrap();
                check(
                    (api().cs1_gemm)(
                        fixed,
                        xd.at(at * k * 2),
                        wd.at(0),
                        y.at(0),
                        m as i32,
                        n as i32,
                        k as i32,
                        n as i32,
                        st,
                    ),
                    "fixed gemm",
                )
                .unwrap();
                cuda::download(&mut out, y.at(0), st).unwrap();
            }
            out
        };
        let all = rows(0, max_m);
        // every output was written (the comparisons below are byte for byte against this)
        let (values, _) = all.as_chunks::<2>();
        assert!(values.iter().all(|b| !bf16::from_le_bytes(*b).is_nan()));
        let row = |r: usize| &all[r * n * 2..(r + 1) * n * 2];
        // fewer rows, and rows that sit lower in the full call, as a branch's tokens do
        for (at, m) in [
            (0usize, 1usize),
            (0, 2),
            (0, 3),
            (0, 8),
            (0, 63),
            (0, 64),
            (0, 65),
            (0, 256),
            (0, 1000),
            (0, 1024),
            (0, 3109),
            (1, 2),
            (37, 64),
            (64, 65),
            (1000, 200),
            (3000, 1096),
        ] {
            assert!(
                rows(at, m) == all[at * n * 2..(at + m) * n * 2],
                "rows {at}..{} changed at {n} x {k}",
                at + m
            );
        }
        // the first and last rows against float64, so the product itself is right
        for r in [0, max_m - 1] {
            let want: Vec<f64> = (0..n)
                .map(|j| {
                    (0..k)
                        .map(|c| x[r * k + c].to_f64() * w[j * k + c].to_f64())
                        .sum()
                })
                .collect();
            let (got, _) = row(r).as_chunks::<2>();
            let scale = want.iter().fold(0f64, |m, v| m.max(v.abs()));
            let worst = got
                .iter()
                .zip(&want)
                .map(|(b, v)| (bf16::from_le_bytes(*b).to_f64() - v).abs())
                .fold(0f64, f64::max);
            assert!(
                worst <= 1e-2 * scale,
                "{n} x {k}, row {r}: {worst} vs {scale}"
            );
        }
    }
    // SAFETY: created above and not destroyed before.
    unsafe { (api().cs1_gemm_destroy)(fixed) };
}
#[path = "vision_v2_kernels.rs"]
mod vision_v2;

#[test]
#[ignore = "needs sm89 CUDA, rebuilt matched symbols; requalify on other libraries/devices"]
fn matched_gemm_rows_equal_complete_ordinary_projection() {
    let st = setup();
    let create = api().matched_create().unwrap();
    let compatible = api().matched_compatible().unwrap();
    // Actual 4B weight shapes and complete-prompt lengths from qualification.
    for (n, k) in [
        (12352usize, 2560usize),
        (2560, 4096),
        (10240, 2560),
        (18432, 2560),
        (2560, 9216),
    ] {
        for reference in [214usize, 219, 245, 309, 437, 867, 1179, 2293] {
            // SAFETY: plain positive-size cuBLAS context creation, destroyed below.
            let ordinary = unsafe { (api().cs1_gemm_create)(32 << 20) };
            let matched = unsafe { create(32 << 20, reference as i32) };
            assert!(!ordinary.is_null() && !matched.is_null());
            let x = random(reference * k, reference as u64, 2.0);
            let w = random(n * k, n as u64, 0.05);
            let (xd, wd) = (to_device(&x, st), to_device(&w, st));
            let y = DeviceBuffer::new(reference * n * 2).unwrap();
            let project = |handle, at: usize, rows: usize| {
                let mut output = vec![0; rows * n * 2];
                // SAFETY: each checked window is inside x; y has reference rows.
                unsafe {
                    check(
                        (api().cs1_gemm)(
                            handle,
                            xd.at(at * k * 2),
                            wd.at(0),
                            y.at(0),
                            rows as i32,
                            n as i32,
                            k as i32,
                            n as i32,
                            st,
                        ),
                        "matched row probe",
                    )
                    .unwrap();
                    cuda::download(&mut output, y.at(0), st).unwrap();
                }
                output
            };
            // SAFETY: valid handles/dimensions; comparison does not run kernels.
            assert_eq!(
                unsafe { compatible(ordinary, matched, reference as i32, n as i32, k as i32) },
                1
            );
            let full = project(ordinary, 0, reference);
            for (at, rows) in [
                (0, 1),
                (0, 63),
                (0, 64),
                (1, 64),
                (17, 64),
                (reference - 1, 1),
                (reference / 2, reference - reference / 2),
                (0, reference),
            ] {
                // Probe only legal windows of this admitted full matrix.
                assert!(at + rows <= reference);
                assert_eq!(
                    unsafe {
                        compatible(
                            std::ptr::null_mut(),
                            matched,
                            rows as i32,
                            n as i32,
                            k as i32,
                        )
                    },
                    1
                );
                assert_eq!(
                    project(matched, at, rows),
                    full[at * n * 2..(at + rows) * n * 2],
                    "N={n} K={k} reference={reference} at={at} rows={rows}"
                );
            }
            // SAFETY: downloads drained all uses, both contexts owned here.
            unsafe {
                (api().cs1_gemm_destroy)(matched);
                (api().cs1_gemm_destroy)(ordinary);
            }
        }
    }
}

mod batched_gdn;

mod packed_gemm;

mod reused_gemm;

mod shared_suffix;

mod vector_conv;

mod wide_gdn;

mod equivalent_tiles;

mod batched_attention;

#[path = "actual_row_gemm.rs"]
mod actual_row_gemm;

mod seeded_gdn;
