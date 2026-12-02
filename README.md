# ByteHinge v1

ByteHinge compresses the feed-forward scale banks used by BLACKFURY Exact with NVIDIA's Qwen3.8-27B NVFP4 checkpoint. Its CUDA activator restores 192 banks into the layout used by inference. The checkpoint and its four-bit weight codes stay unchanged.

On one RTX 5090, the 1,020 MiB of source scale bytes fit in a 500 MiB device archive. With the archive already in VRAM and the destination prepared, the first GPU activation took a median **0.971 ms** across ten fresh processes. The GPU reconstructed all 192 banks exactly.

## Using the source

1. Obtain the pinned [Qwen3.8-27B NVFP4 checkpoint](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4/tree/482ca0f3832238542f8f5295dde86b5f22711d80) separately. Its safetensors index has SHA-256 `7aa103a2582b7d26631988de33dea19e8a308ee9c239e8e14feb374af30905e2`.
2. Follow the [encoder instructions](encoder/README.md) to build `compact-320-tail4.wh` and its JSON index from the local checkpoint.
3. Build the [CUDA activator](cuda/README.md) and verify the reconstructed banks on an RTX 5090. The historical archive's SHA-256 is `db5620e2e08852a882947b625151ef8911c248708aadb8fa562e641d759259d6`.

The release check regenerated the full archive from the checkpoint, including the original offsets, lengths and hashes of all 192 banks. A fresh build with CUDA 13.3.73 restored all 192 native outputs and preserved both output guards. The first activation in that verification took 0.969 ms and the median of four subsequent activations was 0.944 ms. [Rebuild receipt](cuda/validation.json)

The later [Qwen BF16 embedding integration](integrations/qwen-embedding/README.md) packs token-embedding rows on the BLACKFURY Exact v1.0.6 runtime. Its 677 MiB saving concerns a different tensor and was measured separately.

## Activation measurements

These figures describe the original `compact-320-tail4` qualification. The comparison used the earlier 500 MiB `cdf-control` activator on the same checkpoint and GPU.

| Stage | Previous activator | ByteHinge v1 | Repeats |
|---|---:|---:|---:|
| First GPU activation in a fresh process | 1.497 ms | 0.971 ms | 10 per profile |
| First host call through GPU completion, without measurement events | 1.488 ms | 0.970 ms | 5 per profile |
| Repeated GPU activation | 1.444 ms | 0.942 ms | 62 pairs |

The median upload took **80.24 ms**. Preparing the directory and kernel arguments took another **0.502 ms**. The first-activation range was 0.964–0.998 ms once those steps completed. These timings cover scale restoration only. End-to-end model loading, prefill and decode have separate clocks.

The archive and restoration destination coexist during activation. Their measured joint allocation was **1,284 MiB**. Releasing the source left **784 MiB** resident for the native layout. The archive file itself is 524,281,636 bytes.

The verification compared all 192 banks before and after releasing the source and identified a deliberately corrupted bank. A separate launch-binding test exercised short source and destination buffers, overlap and misalignment. [Qualification record](results/qualification.json) · [First-activation samples](results/first-activation.csv) · [Repeated pairs](results/warm-pairs.csv)

## Source and attribution

I developed ByteHinge for BLACKFURY. This release packages the `tail4_3072_bank` CUDA activation path, its checkpoint encoder, and their verification material. The release was qualified on a single RTX 5090 with a 24-warp launch. The [source provenance](PROVENANCE.md) identifies the original project, checkpoint and historical measurement records.
