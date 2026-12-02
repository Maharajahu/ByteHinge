"""Build the reproducible ByteHinge v1 FFN scale archive on a CPU."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory

import numpy as np
from numba import get_num_threads, set_num_threads

from codec import SIZE, central_rows, gu_options, make_packet, pack_directory, pack_metadata

PROFILE = "compact-320-tail4"
INDEX_SHA = "7aa103a2582b7d26631988de33dea19e8a308ee9c239e8e14feb374af30905e2"
ARCHIVE_SHA = "db5620e2e08852a882947b625151ef8911c248708aadb8fa562e641d759259d6"
ARCHIVE_SIZE = 524_281_636
ROLES = ("gate", "up", "down")


class Checkpoint:

    def __init__(self, folder):
        self.folder = folder.resolve(strict=True)
        index = (self.folder / "model.safetensors.index.json").read_bytes()
        if hashlib.sha256(index).hexdigest() != INDEX_SHA:
            raise ValueError("Checkpoint index differs from the supported Qwen revision")
        self.weight_map = json.loads(index)["weight_map"]
        self.headers = {}

    def scales(self, layer, role):
        key = f"model.language_model.layers.{layer}.mlp.{role}_proj.weight_scale"
        name = self.weight_map[key]
        if Path(name).name != name:
            raise ValueError(f"Unexpected shard filename for {key}")
        path = self.folder / name
        if path not in self.headers:
            with path.open("rb") as source:
                size = struct.unpack("<Q", source.read(8))[0]
                if not 1 <= size <= 100_000_000:
                    raise ValueError(f"Invalid safetensors header in {name}")
                self.headers[path] = (8 + size, json.loads(source.read(size)))
        base, header = self.headers[path]
        record = header[key]
        rows, columns = record["shape"]
        start, end = record["data_offsets"]
        expected_shape = (5120, 1088) if role == "down" else (17408, 320)
        if ((rows, columns) != expected_shape
                or record["dtype"] not in ("U8", "F8_E4M3", "F8_E4M3FN") or start < 0
                or end - start != SIZE or base + end > path.stat().st_size):
            raise ValueError(f"Unexpected scale format for {key}")
        scales = np.memmap(path,
                           dtype=np.uint8,
                           mode="r",
                           offset=base + start,
                           shape=(rows, columns))
        return scales.reshape(rows // 64, 64, columns // 4, 4).transpose(0, 2, 1, 3).copy().ravel()


def packets(gate, up, down):
    choices = gu_options(gate, up)
    shaped = down.reshape(80, 272, 64, 4)
    rounded = np.rint(shaped.mean(axis=(1, 3))).astype(np.uint8)
    for i, role in enumerate(ROLES):
        if role == "down":
            options = [(0, down, b"")]
            for bias in (rounded, *central_rows(shaped)):
                options.append((1, (shaped - bias[:, None, :, None]).ravel(), bias.tobytes()))
        else:
            options = [(kind, values[i * SIZE:(i + 1) * SIZE], biases[i])
                       for kind, values, biases in choices]
        packet = pack_metadata(make_packet(options), role)
        struct.pack_into("<I", packet, 4, 8)
        struct.pack_into("<I", packet, 60, 4)
        yield role, pack_directory(packet)


def pack(checkpoint, output):
    if sys.byteorder != "little":
        raise ValueError("This encoder requires a little-endian host")
    checkpoint = Checkpoint(checkpoint)
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Output directory already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    index = dict(format=PROFILE,
                 steps=320,
                 private=False,
                 index_sha256=INDEX_SHA,
                 banks={},
                 max_code_length=16,
                 dir_bits=20,
                 suffix_bits=4)
    with TemporaryDirectory(prefix=".bytehinge-", dir=output.parent) as temporary:
        staging = Path(temporary) / "archive"
        staging.mkdir()
        binary = staging / (PROFILE + ".wh")
        with binary.open("wb") as dest:
            for layer in range(64):
                for role, packet in packets(*(checkpoint.scales(layer, role) for role in ROLES)):
                    dest.write(bytes(-dest.tell() % 16))
                    index["banks"][f"{layer}.{role}"] = dict(
                        offset=dest.tell(),
                        length=len(packet),
                        sha256=hashlib.sha256(packet).hexdigest())
                    dest.write(packet)
                if (layer + 1) % 16 == 0:
                    print(f"{layer + 1}/64 layers packed", flush=True)
            index["aligned_file_bytes"] = dest.tell()
        with binary.open("rb") as packed:
            index["sha256"] = hashlib.file_digest(packed, "sha256").hexdigest()
        if index["aligned_file_bytes"] != ARCHIVE_SIZE or index["sha256"] != ARCHIVE_SHA:
            raise ValueError("Archive differs from the qualified v1 profile; check shard integrity")
        (staging / (PROFILE + ".json")).write_text(json.dumps(index, indent=2) + "\n",
                                                   encoding="utf-8")
        staging.rename(output)
    return index


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint",
                        type=Path,
                        help="Directory containing the pinned safetensors checkpoint")
    parser.add_argument("output", type=Path, help="New directory for the archive and JSON index")
    args = parser.parse_args()
    set_num_threads(min(12, get_num_threads()))
    result = pack(args.checkpoint, args.output)
    print(f"{result['aligned_file_bytes']:,} bytes, SHA-256 {result['sha256']}")
