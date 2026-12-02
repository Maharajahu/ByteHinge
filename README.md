# ByteHinge

I built ByteHinge to reduce how much VRAM Qwen uses on my RTX 5090 while preserving the exact values the kernels consume. I first worked on the feed-forward network (FFN) scales in NVIDIA's Qwen3.8-27B NVFP4 checkpoint, then integrated the scale storage and a separate token-embedding codec into BLACKFURY Exact on TensorFold.

| Where I use it | What changes | Result on Qwen3.8-27B NVFP4 |
|---|---|---|
| Standalone FFN archive | Pack the scales for 64 layers and restore them on the GPU before inference | 1,020 MiB of raw scales fit in a 500 MiB device archive. All 192 restored banks matched byte for byte. |
| FFN scales during inference | Reuse the space already allocated for GATE, UP and eligible DOWN scale banks | 128 GATE/UP and 51 DOWN banks shared storage in BLACKFURY Exact v1.0.6. The other 13 DOWN banks retained their original format. |
| Token embeddings during inference | Keep each BF16 row packed until a token lookup needs it | The table went from 2,425 to 1,748 MiB including its directory. All 248,320 rows matched the checkpoint byte for byte. |

The **500 MiB** is the size of an archive. The **677 MiB** is memory saved on a separate tensor while the model runs. The FFN storage counters describe copies avoided inside the engine. Each figure has its own baseline.

## Run the standalone archive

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
