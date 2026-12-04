# CUDA backend

Home for high-performance NVIDIA GPU operations and kernel integration. Implement
operations needed by supported models, with hardware-specific optimizations
where needed.

In the [architecture contracts](../../../docs/architecture.md), the shared worker
runtime owns processing orchestration, batching policy, and request bookkeeping.
Model executors own forward passes, device state, and kernel selection. The
shared runtime layers are planned; current workers retain model-specific
pipelines. CUDA and Metal implementations do not need identical internal
structures or a universal tensor abstraction.

The native target combines Rust bindings/dispatch with CUDA C++ kernels and
native host glue. GPU transforms and tensor packing can use this backend while
retaining their processing/batching ownership.

Status: [`qwen3_5/`](qwen3_5/) provides the shared Qwen3.5/3.8 prefill operations
used by the Cua-S1 and Open-Jev native workers. See the
[supported-model coverage](../../../docs/supported-models.md) for validation scope.

## Laya on Hopper

The `omni-cuda` Rust crate and `kernels/` / `tools/` provide the ABI 2 Hopper
library shared by native Laya and the Vela 2.0 0.3B encoder. It is independent
of Qwen's `cs1_*` library. Allocation, streams and captured graphs stay on the
executor's owning thread; buffers outlive queued device work.
The AOT build uses CUDA and TileLang; serving needs the compiled library and
rotary tables, without Python, PyTorch or TileLang. Only `sm_90a` is supported.

An ABI 1 Laya bundle is not compatible: rebuild `liblaya_cuda.so` and its
`build-manifest.json`, regenerate the checkpoint-bound rotary tables and
`tables.json`, and rebuild the native worker from the same checkout. Follow the
[native Laya migration recipe](../../../recipe/laya/native/README.md#abi-1-to-2-migration)
for the commands, and see [third-party sources](THIRD_PARTY.md) for attribution.
