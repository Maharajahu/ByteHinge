# ByteHinge

**Lossless GPU storage for local inference. Built on BLACKFURY with an RTX 5090.**

[![Release v1.1.0](https://img.shields.io/badge/Release-v1.1.0-238636?style=for-the-badge&logo=github&logoColor=white)](https://github.com/Maharajahu/ByteHinge/releases/tag/v1.1.0)
[![Download SM120a](https://img.shields.io/badge/Download-SM120a-2563eb?style=for-the-badge&logo=nvidia&logoColor=white)](https://github.com/Maharajahu/ByteHinge/releases/download/v1.1.0/bytehinge-v1.1.0-sm120a.zip)
[![Build & verify](https://img.shields.io/badge/Build_%26_Verify-CUDA-374151?style=for-the-badge)](cuda/README.md)
[![Benchmarks](https://img.shields.io/badge/Benchmarks-RTX_5090-374151?style=for-the-badge)](#ffn-activation-time)
[![License Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-374151?style=for-the-badge)](LICENSE)

[Release notes](https://github.com/Maharajahu/ByteHinge/releases/tag/v1.1.0) · [Download ZIP](https://github.com/Maharajahu/ByteHinge/releases/download/v1.1.0/bytehinge-v1.1.0-sm120a.zip) · [Build guide](cuda/README.md) · [Benchmark data](results/qualification.json)

[Encoder](encoder/README.md) · [SHA-256 checksums](https://github.com/Maharajahu/ByteHinge/releases/download/v1.1.0/SHA256SUMS.txt) · [Source provenance](PROVENANCE.md)

[![Follow @dandumt23 on X](https://img.shields.io/badge/Follow_%40dandumt23-111111?style=for-the-badge&logo=x&logoColor=white)](https://x.com/dandumt23)
[![Buy Me a Coffee](https://img.shields.io/badge/Buy_Me_a_Coffee-FFDD00?style=for-the-badge&logo=buymeacoffee&logoColor=black)](https://buymeacoffee.com/dumitrescup)

[Follow @dandumt23 on X](https://x.com/dandumt23) · [Buy Me a Coffee](https://buymeacoffee.com/dumitrescup)

I built ByteHinge to fit more of NVIDIA's Qwen3.8-27B NVFP4 working data in GPU memory without changing the exact values the kernels consume. It packs FFN scales and BF16 token embeddings; it does not change the checkpoint's NVFP4 weight codes.

## Results at a glance

| Use case | What changes | Result on Qwen3.8-27B NVFP4 |
|---|---|---|
| **Standalone FFN archive** | Pack scales for 64 layers and restore them on the GPU before inference | **1,020 MiB raw → 500 MiB packed**; all **192 banks** restored byte for byte |
| **In-place FFN scales** | Reuse existing allocations when switching layouts in BLACKFURY Exact v1.0.6 | **713.2 MiB** of duplicate buffers avoided across **179 of 192 banks**; the other 13 retained their original layout |
| **BF16 token embeddings** | Store each row packed and reconstruct it at lookup | **2,425 → 1,748 MiB** including the directory; all **248,320 rows** matched byte for byte |

These are separate measurements. The first is archive size, the second counts duplicate allocations avoided rather than free VRAM, and the third measures the embedding table. Don't add them together.

## Quick start

The v1.1.0 download provides prebuilt SM120a CUDA modules for use with the source and integration instructions. It is not a standalone inference engine and does not include model weights.

### Run the standalone archive

1. Obtain the pinned [NVIDIA Qwen3.8-27B NVFP4 checkpoint](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4/tree/482ca0f3832238542f8f5295dde86b5f22711d80).
2. Build the archive and its bank index from your local checkpoint. [Encoder instructions](encoder/README.md)
3. Compile the SM120a CUDA activator and compare each restored bank with its reference hash. [Build and verify on the GPU](cuda/README.md)

For the release check I rebuilt the 524,281,636-byte archive and reproduced the offsets, lengths and hashes of all 192 banks. A fresh CUDA 13.3.73 build restored them all and left both output guards intact. [Rebuild receipt](cuda/validation.json)

## FFN activation time

I timed the first activation on one RTX 5090 with the archive already in VRAM and the destination ready. Both activators used a 500 MiB archive on the same checkpoint. Each entry below is a median.

| Stage | Earlier activator (`cdf-control`) | ByteHinge (`compact-320-tail4`) | Samples |
|---|---:|---:|---:|
| First GPU activation in a fresh process | 1.497 ms | 0.971 ms | 10 per configuration |
| First host call through GPU completion | 1.488 ms | 0.970 ms | 5 per configuration |
| Repeated GPU activation | 1.444 ms | 0.942 ms | 62 pairs |

Uploading the archive took 80.24 ms. Preparing its directory and kernel arguments took another 0.502 ms. While the archive and destination coexisted they occupied 1,284 MiB. Releasing the archive left 784 MiB for the native layout. In the separate release rebuild, the first GPU activation took 0.969 ms and the next four had a median of 0.944 ms. [Qualification data](results/qualification.json) · [First-activation samples](results/first-activation.csv) · [Repeated pairs](results/warm-pairs.csv)

## BLACKFURY Exact integrations

- **FFN scales.** I reused existing device allocations when prefill and decode required different layouts for the same bank. In the v1.0.6 run, the GATE/UP and DOWN counters reported 510 MiB and 203.2 MiB of duplicate storage avoided, respectively. The engine also needs working memory when it switches layouts, so those counters alone do not measure total free VRAM. [FFN integration](integrations/qwen-ffn/README.md)
- **BF16 embeddings.** The loader chooses a compact exponent representation for each row and preserves the full BF16 word for exceptions. The GPU reconstructs the selected rows during lookup. The pinned checkpoint and its NVFP4 weight codes stay unchanged. [Embedding format and GPU test](integrations/qwen-embedding/README.md)

I developed ByteHinge for BLACKFURY. TensorFold supplies the inference platform used by the engine integrations. [Source provenance and attribution](PROVENANCE.md)

## License

I release my ByteHinge code under the [Apache License, Version 2.0](LICENSE). Copyright 2026 Maharajahu. [Attribution and notices](NOTICE)
