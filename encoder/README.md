# Encode the Qwen FFN scale archive

I use this CPU encoder to pack the gate, up and down scale tensors from each of Qwen's 64 layers. Supply a local copy of the pinned checkpoint. The encoder opens the shards read-only and checks the index before packing. [NVIDIA Qwen3.8-27B NVFP4 checkpoint](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4/tree/482ca0f3832238542f8f5295dde86b5f22711d80)

Run the following from the repository root on a little-endian host with Python 3.11 or 3.12. Specify a new output directory.

```sh
python -m pip install -r encoder/requirements.txt
python encoder/test_encoder.py
python encoder/pack.py /path/to/Qwen3.8-27B-NVFP4 ./archive
```

`archive/compact-320-tail4.bh` contains the packed scale data. Its companion `.json` lists the byte offset, length and SHA-256 of each bank. The encoder checks the finished archive against the reference before writing the output directory. Existing archives with the reference hash work under any filename.

| Field | Reproduction target |
|---|---|
| Checkpoint index SHA-256 | `7aa103a2582b7d26631988de33dea19e8a308ee9c239e8e14feb374af30905e2` |
| Archive bytes | 524,281,636 |
| Archive SHA-256 | `db5620e2e08852a882947b625151ef8911c248708aadb8fa562e641d759259d6` |

The encoder selects a reversible predictor for each bank, builds canonical length-limited codes for symbol pairs and writes the streams in GPU consumption order. The final segments use four-bit refills. Offsets are stored in 20 bits and packet starts are aligned to 16 bytes. Worker threads run on the CPU. Archive encoding time and GPU activation time measure different operations.
