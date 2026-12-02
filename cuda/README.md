# Resident scale activation on RTX 5090

I use `tail4_3072_bank` to restore all 192 FFN scale banks from the pinned Qwen3.8-27B NVFP4 archive into their native BLACKFURY layout. It launches 24 warps per block. For the activation measurements I uploaded the archive and its directory to VRAM before starting the timer.

## Build and verify

Use Python 3.9+, an NVIDIA RTX 5090, an NVIDIA driver supporting the installed CUDA toolkit, and nvcc with SM120a support. On Windows use an x64 Visual Studio developer shell with the host compiler and nvcc on PATH. The test uses the operating system CUDA driver and the Python standard library.

```shell
python cuda/build.py
python cuda/verify.py archive/compact-320-tail4.bh archive/compact-320-tail4.json
```

Use `--nvcc PATH` to select an installed toolkit. The verifier accepts `--device N`, `--repeats N` and `--cubin PATH`. The pinned archive's SHA-256 is `db5620e2e08852a882947b625151ef8911c248708aadb8fa562e641d759259d6`. The verifier checks the hash and every input bank boundary before accessing the GPU. It also checks both output guards and all 192 output hashes against independently derived native checkpoint hashes in `native-banks.json`. That manifest contains a bank name, archive offset/length, output offset/length and native SHA-256 for each bank. It contains no model weights.

The JSON output reports setup separately from kernel time. Setup covers the two host-to-device copies, destination initialization and a synchronization. The first timed launch reconstructs all banks into an already allocated destination. Subsequent measurements reuse the same buffers. Host validation and per-bank device readback occur outside these GPU timers. The output uses 820,264,960 bytes. The source allocation including alignment and the directory requests 524,286,464 bytes.

The CUDA sources come from the ByteHinge v1 `compact-320-tail4` implementation. `octets.cuh` preserves its generated transpose helper. The build selects the release entry point from the original translation unit. Different compilers can produce different cubin hashes, so I check every restored bank against its reference.
