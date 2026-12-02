# Qwen FFN scale storage in BLACKFURY Exact v1.0.6

I use these two Zig modules in the CUDA backend for Qwen3.8-27B NVFP4. They implement the host half of the scale-sharing optimization. They work with the full engine's model loader, projection kernels, graph scheduler and scratch allocator.

- `ffn_scales.zig` checks DOWN scale banks with the production encoder, records which can use six bits and binds the GATE, UP and eligible DOWN scale pointers to their existing device allocations. The other DOWN banks keep their full-width path. The compact representation holds 192 bytes per 256-byte tile. A flagged GATE/UP validation fails the load.
- `ffn_layout.zig` switches the existing buffers between canonical and interleaved layouts before graph capture or replay. The transition runs on the engine stream, writes into disjoint scratch, and publishes the resulting bytes to the original addresses. The module also restores the canonical representation for an ineligible DOWN fallback. If the transition fails partway through, the instance rejects subsequent dispatch.

On the pinned checkpoint the release shared the addresses of all 128 GATE/UP banks and 51 of the 64 DOWN banks. These counts come from examining the model. Changing the weights can change whether a bank is eligible. The model's caller supplies 64 layers, hidden width 5,120 and FFN width 17,408.

## Reproduce the host integration

I extracted the modules from the Windows build that produced `tensorfold-native.exe` with SHA-256 `688363ede68abc059566fd0ebcbbd56d6590a32911765b8ae498438c12e4f7f1`. The source package uses the ByteHinge name, retains the existing CUDA entry-point ABI and routes two profile settings through a thin adapter. The original host source hashes are recorded in [the overlay tool](stage_release.py).

To obtain the exact release CUDA images and profile settings, start with `tensorfold-native.exe` from the [published Windows runtime](https://github.com/Maharajahu/qwen3.8-27b-nvfp4-blackfury-exact-tensorfold/releases/tag/v1.0.6). From this directory:

```sh
python stage_release.py --release-exe /path/to/tensorfold-native.exe --out /new/path/ffn-overlay
```

The tool checks the executable's SHA-256 and the hashes of its embedded modules and settings. It stages all six directly referenced CUDA images, the configuration adapter, and the layout and scale Zig source. A compatible engine imports `ffn_layout.zig` and `ffn_scales.zig`. The executable contains compiled kernels; building an inference runtime still requires the matching TensorFold/BLACKFURY family interfaces and its other sources.

To reproduce the original model loader's wiring in the existing BLACKFURY development tree, use the source-based mode:

```sh
python stage_release.py --family /path/to/engine/zig/src/families/qwen3_5 --out /new/path/host-overlay
```

This mode matches the two original source files and three CUDA images by SHA-256. It generates small wrapper modules that preserve the model loader's original import paths. Copy the overlay's files into **a disposable copy's** `zig/src/families/qwen3_5/` and run its native build with Zig 0.17.0, the same CUDA fatbins and configuration. The input family remains untouched. For either mode, to use your own builds of the GATE/UP and DOWN scale images, add `--codecs /path/to/cubins`.

I rebuilt the Windows `native` target with this overlay and ran `test-qwen35-verify-opt-host` against the matching source tree. All 12 build steps and 39 host tests passed. The executable-based and source-based extraction paths produced identical configuration bindings and matching shared CUDA images. These checks cover packaging, compilation and host behavior. GPU integration checks are documented in the [FFN test instructions](../README.md).

I use the shipping engine's full scale compute image for three distinct entry points: `wh_encode_scales` qualifies a bank, `wh_split6` consumes the eligible GATE/UP format on its applicable lane, and `wh_down6` consumes eligible DOWN scales. The standalone range validator in this package implements a narrower test surface. The stage tool retains the original full image, along with the engine's separate paired, narrow and verified FFN compute dependencies.

For a different host, implement the `ffn_profile.zig` adapter's `gateMode() !u64` and `clusterEnabled() !bool` using your configuration source. My production settings enable compact banks, GATE/UP and DOWN scale sharing, interleaved GATE/UP mode (2), paired FFN scope (2) and the verified FFN cluster. The original loader opens the scale state before the interleaving state, binds transition scratch after arena allocation, and calls `select` before any graph capture/replay that expects a new layout. Forward dispatch sends the raw-projection fallback through `fallbackDown`. Its shutdown path deinitializes interleaving before freeing the underlying scale storage.

The host code uses TensorFold's existing CUDA and QMMF interfaces. TensorFold is credited to Ash and its contributors. I developed the ByteHinge FFN integration for BLACKFURY. See [project provenance](../../../PROVENANCE.md).
