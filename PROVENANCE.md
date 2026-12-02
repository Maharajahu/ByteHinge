# Source provenance

I developed ByteHinge for BLACKFURY. The standalone FFN archive and CUDA activator use the `compact-320-tail4` format. The BLACKFURY Exact v1.0.6 integrations reuse FFN scale storage during inference and compress the separate BF16 token-embedding table.

## Standalone FFN archive

The encoder in `encoder/` reads the scale tensors from a local copy of NVIDIA's pinned Qwen checkpoint. The CUDA source in `cuda/` contains the `tail4_3072_bank` activator. The image used for the original timing comparison had SHA-256 `69188c09d6341d8e19381142bed9ec57530e78ad0e13a22fc5ab6a0fad109d84`. Different compiler versions can produce different binaries. I verify the archive hash and all 192 reconstructed banks against the checkpoint. [CUDA build and verification](cuda/README.md)

The qualification record contains the original activation measurements. The source hashes identify the records used to extract the two CSV files. Each paired row records the old and new GPU times in milliseconds. In the first-activation file, an empty GPU-time field marks a run timed on the host through completion of the CUDA stream. [Qualification record](results/qualification.json) · [Source hashes](results/source-sha256.json)

## Engine and model

I built BLACKFURY Exact on TensorFold and integrated ByteHinge into its Qwen runtime. TensorFold and its contributors supply the base inference runtime and CUDA implementation. The source files retain applicable contributor and third-party notices. The embedding integration identifies the original file and CUDA image by hash. [FFN integration](integrations/qwen-ffn/README.md) · [Embedding sources](integrations/qwen-embedding/README.md) · [TensorFold](https://github.com/ashhart/TensorFold)

The Qwen team developed the base model. NVIDIA distributes the NVFP4 checkpoint used for these tests. Checkpoint files and CUDA tooling are obtained separately under their respective terms. [Pinned NVIDIA checkpoint](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4/tree/482ca0f3832238542f8f5295dde86b5f22711d80)
