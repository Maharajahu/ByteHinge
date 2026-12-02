# ByteHinge BF16 embedding rows for Qwen

BLACKFURY Exact v1.0.6 stores Qwen's BF16 token embedding table in GPU memory and reconstructs the selected rows during lookup. On the Qwen3.8-27B NVFP4 checkpoint, this saved **709,889,536 bytes (677 MiB)** after including the directory. Its loader verified every byte of all 248,320 rows on the GPU. This optional integration operates on token embeddings. The original ByteHinge v1 scale archive and its activation measurements are documented [at the package root](../../README.md).

| v1.0.6 measured table | Value |
| --- | ---: |
| Width × rows | 5,120 × 248,320 |
| Original BF16 bytes | 2,542,796,800 |
| Packed bytes including the directory | 1,832,907,264 |
| Rows using 3-bit / 4-bit exponents / raw storage | 244,775 / 3,545 / 0 |
| Explicit exception words | 19,746,942 |

The table occupied 27.92% less memory. A separate RTX 5090 lookup microbenchmark found that adaptive unpacking took longer than raw gathering on its tested shapes. For 16 rows, the median was 2.33 µs for packed lookup and 1.83 µs for raw lookup. End-to-end decode and prefill depend on the rest of the runtime. [Published model measurements](https://github.com/Maharajahu/qwen3.8-27b-nvfp4-blackfury-exact-tensorfold/blob/v1.0.6/results/blackfury-v1.0.6/bytehinge-measurements.json)

## Run the standalone GPU check

Use an RTX 5090, the NVIDIA CUDA Toolkit with SM 120 support, and a supported C++ host compiler. Run in this directory. On Windows, use an x64 Visual Studio developer shell.

```powershell
nvcc -std=c++17 -O2 -arch=sm_120 test_embedding.cu -o embedding_test.exe
.\embedding_test.exe
```

On Linux, change the output name to `embedding_test` and run `./embedding_test`. The check generates its own input words, directory and token IDs in memory. It exercises the five kernels used by the measured configuration over five repetitions.

* Thirteen rows cover every BF16 bit pattern. Other rows force both packed layouts, with and without exceptions. Signed zero, subnormals, infinities and NaN payloads occur at tile boundaries.
* Pack and sequential restore use batches starting at rows 0, 7 and 14. The lookup cases use 1, 16, 17 and 127 IDs, including repeated IDs. The test compares output with the original host words and checks input buffers and boundary sentinels.
* Flipping one output bit must trip the device comparison. Overstating one row's exception count must trip the packer. Success prints `PASS` and exits with code zero.

## Row format and launch contract

Each descriptor contains a 16-byte heap offset and a metadata word. The top two bits select raw, 3-bit or 4-bit storage (tags 0, 1 or 2). The remaining 30 bits give the exception count. To choose storage, count exponents outside each candidate's range and compare the rounded sizes. Start with a raw row, then try 3 bits and 4 bits in order. Switch only on a strictly smaller size.

| Layout | Exponents | Stored bytes before 16-byte alignment |
| --- | --- | ---: |
| Raw | Any | 10,240 |
| 3-bit | 115 through 122 | 5,120 + 640 × 3 + 4 × exceptions |
| 4-bit | 108 through 123 | 5,120 + 640 × 4 + 4 × exceptions |

Packed rows store sign and mantissa as one byte per word, followed by exponent planes, then 32-bit exception entries holding a column index and the complete original 16-bit word. The GPU may append exceptions in different orders. Reconstruction restores the original words exactly. The release loader rounds the complete heap to 256 bytes before appending the 8-byte-per-row directory.

Pass valid in-range token IDs, 16-byte aligned row buffers and distinct input/output storage. Supply the chunk's raw rows to the packer, but index the full directory with `first + blockIdx.x`. Pass a zeroed error counter before verification. Keep uploads, kernels and the verification readback ordered on the same stream, or establish explicit dependencies across streams.

| Entry point | Grid x × y | Threads per block | Use |
| --- | --- | ---: | --- |
| `bh_embed_pack` | chunk rows × 1 | 256 | Pack supplied raw rows |
| `bh_embed_restore` | chunk rows × 5 | 128 | Restore consecutive rows for verification |
| `bh_embed_equal` | ceil(16-byte vectors / 256) × 1 | 256 | Count unequal vectors |
| `bh_embed_lookup_short` | requested rows × 5 | 128 | Gather up to 16 rows |
| `bh_embed_lookup` | requested rows × 1 | 256 | Gather more than 16 rows |

## Source and notices

[Maharajahu](https://github.com/Maharajahu) created ByteHinge for BLACKFURY. `bf105_embedding.cu` is a byte-for-byte copy of the CUDA source in the BLACKFURY Exact v1.0.6 integration. All five kernels above come from that file. It also includes `bh_embed_hot_short`, `bh_embed_hot_long` and `bh_embed_hot_restore` for an experimental layout with an uncompressed prefix of 8,192 rows. The published measurements and the test above cover the release's adaptive layout (mode 2). The hot-prefix layout belongs to mode 3.

| Artifact | SHA-256 |
| --- | --- |
| Original CUDA source | `61dd5193469ff303388e1659278f8bd7335dcbd9603ac7115bd81393b2857e7f` |
| CUDA image used by the released embedding component | `44011dd6f4ab00c55895eb4f5c2abcce0b46ad5d9b02b042808ee55a211528d9` |

`test_embedding.cu` is the synthetic component test prepared with this package. It uses the CUDA runtime headers and links the locally installed CUDA runtime. The kernel file carries no separate license header. See the [package provenance and third-party notices](../../PROVENANCE.md) and [BLACKFURY contributor credits](https://github.com/Maharajahu/qwen3.8-27b-nvfp4-blackfury-exact-tensorfold/blob/08eb132f56d9c40ffb9b8303dd5e631712e657da/CREDITS.md) for the source and tool attribution.
