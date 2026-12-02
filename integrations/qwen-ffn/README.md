# Qwen FFN scale sharing in BLACKFURY Exact v1.0.6

I use these CUDA transitions to let prefill and draft verification use the same allocated GATE, UP and eligible DOWN scale banks. Prefill reads the original bytes. Verification uses a six-bit representation. I switch layouts on the engine's CUDA stream, using scratch space before publishing the new bytes back to the original addresses. The checkpoint stays unchanged.

This directory contains the code for the scale transitions, the host-side eligibility and publication logic, and the reversible reordering of DOWN weight nibbles. The matmuls, checkpoint loader, graph capture and scheduler are part of the BLACKFURY/TensorFold engine. The standalone test below exercises the transitions directly.

## What gets stored

This implementation targets the 64-layer Qwen3.8-27B NVFP4 shape: hidden width 5,120 and FFN width 17,408. One bank holds 5,570,560 original scale bytes. For a bank whose bytes all lie in the inclusive range 64 to 127, the packed form holds 4,177,920 bytes. The upper two bits are identical across these values and can be reconstructed on lookup or on restoration.

At load time, I validate the entire bank before admitting the packed layout. On the pinned checkpoint, all 128 GATE/UP banks and 51 of the 64 DOWN banks qualified. The other 13 DOWN banks keep their original representation. The code reuses 747,847,680 bytes (**713.20 MiB**) of otherwise separate six-bit scale storage. The full physical buffer remains available when the engine restores the original layout. Transitions also need scratch memory, so this count and the device's free-VRAM counter measure different things. [Runtime flags and recorded bank counts](https://github.com/Maharajahu/qwen3.8-27b-nvfp4-blackfury-exact-tensorfold/blob/v1.0.6/results/blackfury-v1.0.6/bytehinge-measurements.json)

## Build and test

From this directory, use Python 3 and NVIDIA nvcc with SM120a support. On Windows, run the commands inside a Visual Studio x64 developer shell with nvcc on PATH.

```sh
python build.py --test
```

`build.py` compiles four CUDA modules and runs a checkpoint-free test at the actual bank dimensions. The test runs two full GATE/UP transitions in each direction, checks all original code and scale bytes, and verifies that packed publication leaves the unused tail bytes untouched. It checks the DOWN scale layout against the extraction from the production encoder, verifies DOWN code nibble reordering in place, and requires four out-of-range scale values to trigger rejection. Guard bytes around all eight allocations must remain intact.

For the engine integration, see [host sources and staging instructions](host/README.md).

For a separate check on the real weights, install NumPy and point this command at a local copy of the [pinned Qwen checkpoint](../../encoder/README.md). It uses the checkpoint reader shipped in this repository and runs entirely on the CPU.

```sh
python check_checkpoint.py /path/to/Qwen3.8-27B-NVFP4
```

I reproduced all 192 [native-bank digests](../../cuda/native-banks.json) and recovered the original bytes for each eligible bank. The 13 fallback DOWN banks matched their original bytes. The test also detected an invalid scale and a one-bit change to the packed data on both projection paths. I rebuilt the Windows engine with the published Zig integration and the original CUDA images in a separate checkout. All 12 build steps and 39 host tests passed.

| Source | GPU entry point | Purpose |
|---|---|---|
| `gate_up_alias.cu` | `ffn_gu_alias` | Paired GATE/UP code and scale transition, both directions |
| `down_scale_codec.cu` | `cycle_down_scales` | DOWN scale transition for a validated bank |
| `validate_scales.cu` | `wh_encode_scales` | Range check and reference split-six encoding |
| `down_code_order.cu` | `pair_down_bank` | Reversible reorder of DOWN weight nibbles |

The first two files are the original CUDA translation units. The other two contain the corresponding functions extracted from larger production modules. I retained their entry-point names for compatibility. The [provenance record](provenance.json) identifies the four original GPU images by SHA-256 and their byte offsets in the public executable. Each image matches the corresponding archived build. Compiler changes and extracting individual functions can change an image hash.

To recover those exact four GPU modules, use the executable from the [public BLACKFURY Exact v1.0.6 Windows release](https://github.com/Maharajahu/qwen3.8-27b-nvfp4-blackfury-exact-tensorfold/releases/tag/v1.0.6). This command verifies its SHA-256 and each extracted image before publishing the new directory.

```sh
python extract_release.py --release-exe /path/to/tensorfold-native.exe --out build/release-images
```

`ffn_pair.cubin` and `ffn_scale_compute.cubin` contain the original matmul consumers as well as the functions extracted for the standalone test. The source build above uses each extracted function in its own translation unit.

## What I measured

These are two independent experiments on the RTX 5090, each with two OFF and two ON runs in OFF/ON/ON/OFF order. Each request used 129,024 fresh input tokens, 2,048 generated tokens, and DFlash2. I used the same executable within each comparison. The two experiments used different development builds. The release executable SHA-256 is `688363ede68abc059566fd0ebcbbd56d6590a32911765b8ae498438c12e4f7f1`.

| Feature toggled | Median free VRAM in decode, OFF / ON¹ | Native decode, OFF / ON |
|---|---:|---:|
| GATE/UP sharing | 2,381 / 2,827 MiB | 362.78 / 363.01 tok/s |
| DOWN sharing | 4,781 / 4,921 MiB | 362.85 / 363.14 tok/s |

¹ Median of each run's sampled minimum. Output token IDs, visible text, reasoning, finish reason, draft counters and verification widths matched in every run. The change in decode speed was below 0.1% for each switch. [Per-run data and historical GPU checks](measurements.json)

I report the original v1 FFN *archive and activation* separately in the [project README](../../README.md). This path addresses steady-state inference memory. The [embedding integration](../qwen-embedding/README.md) targets a different tensor.

## Credits

Copyright 2026 Maharajahu for the ByteHinge contributions, under [Apache-2.0](../../LICENSE). I developed this integration on TensorFold's native CUDA platform. The QMMF code in the full engine uses TensorFold's CUDA implementation and @jschmied's NVFP4 work. The full images retain the [TensorFold notice](licenses/TensorFold-NOTICE.txt), [Apache-2.0 license](licenses/TensorFold-Apache-2.0.txt) and [prior MIT notice](licenses/TensorFold-MIT.txt). [Engine credits](https://github.com/Maharajahu/qwen3.8-27b-nvfp4-blackfury-exact-tensorfold/blob/fd810b2e094d2a0a727c604b7ec4b42496775473/CREDITS.md)

