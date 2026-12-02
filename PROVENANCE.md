# Source provenance

I developed the ByteHinge v1 FFN scale archive and CUDA activator for BLACKFURY. The release source comes from the final standalone implementation of `compact-320-tail4`. Earlier research tools, alternate codecs, private workstation configuration, checkpoint data and GPU captures are outside this source release.

The encoder and CUDA directories provide the portable packaging of that source. The original GPU image for the recorded comparison had SHA-256 `69188c09d6341d8e19381142bed9ec57530e78ad0e13a22fc5ab6a0fad109d84`. Rebuilding with a different compiler may change the image hash. The archive and reconstructed-bank checks identify the representation independently of compiler output.

The [qualification JSON](results/qualification.json) retains the original measurements. The [input hashes](results/source-sha256.json) identify the historical source records from which the two CSV files were extracted. Each row in the paired file records the old and new GPU times in milliseconds. In the first-activation file, an empty GPU-time field identifies the run timed solely on the host through completion of the CUDA stream.

The upstream checkpoints and any CUDA or TensorFold tooling retain their own terms and attributions. The [Qwen checkpoint](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4/tree/482ca0f3832238542f8f5295dde86b5f22711d80) is distributed by NVIDIA. [TensorFold](https://github.com/ashhart/TensorFold) provides the inference platform for the later BLACKFURY integration. Author notices in source files remain applicable.
