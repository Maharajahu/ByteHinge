"""Check all FFN scale representations against the anchored native-bank hashes, on CPU."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def encode(tiles):
    groups = tiles.reshape(len(tiles), -1, 8)
    if int(groups.min()) < 64 or int(groups.max()) > 127:
        raise ValueError("scale outside the inclusive 64..127 range")
    head = (groups[:, :, :4] & 63) | ((groups[:, :, 4:] & 48) << 2)
    tail = (groups[:, :, 4::2] & 15) | ((groups[:, :, 5::2] & 15) << 4)
    return np.concatenate([head.reshape(len(tiles), -1), tail.reshape(len(tiles), -1)], axis=1)


def restore(packed, width):
    lanes = width // 8
    packed = packed.reshape(-1, 6 * lanes)
    head = packed[:, :4 * lanes].reshape(-1, lanes, 4)
    tail = packed[:, 4 * lanes:].reshape(-1, lanes, 2)
    low = np.empty_like(head)
    low[:, :, 0::2] = tail & 15
    low[:, :, 1::2] = tail >> 4
    return np.concatenate([64 | (head & 63), 64 | ((head >> 2) & 48) | low], axis=-1).reshape(-1, width)


def negative_controls(tiles, width):
    bad = tiles.copy()
    bad.reshape(-1)[37] ^= 64
    try:
        encode(bad)
    except ValueError:
        pass
    else:
        raise ValueError("range corruption went undetected")
    compact = encode(tiles)
    compact[0, 37] ^= 1
    require(not np.array_equal(restore(compact, width), tiles), "packed mutation went undetected")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--package-root", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    root = args.package_root.resolve(strict=True)
    sys.path.insert(0, str(root / "encoder"))
    from pack import Checkpoint

    cp = Checkpoint(args.checkpoint)
    index = {r[0]: (r[4], r[5]) for r in json.loads((root / "cuda/native-banks.json").read_bytes())}
    require(len(index) == 192, "expected 192 reference entries")

    def check_hash(value, name):
        size, digest = index[name]
        require(value.flags.c_contiguous and value.nbytes == size and hashlib.sha256(value).hexdigest() == digest,
                f"size or digest differs for {name}")

    fallback = []
    source_bytes = logical_bytes = 0
    for layer in range(64):
        gate, up, down = (cp.scales(layer, role) for role in ("gate", "up", "down"))
        source_bytes += gate.nbytes + up.nbytes + down.nbytes
        both = np.stack([gate.reshape(272, 80, 8, 8, 4), up.reshape(272, 80, 8, 8, 4)], axis=3)
        tiled = both.reshape(68, 4, 80, 512).transpose(0, 2, 1, 3).copy().reshape(-1, 512)
        compact = encode(tiled)
        half = compact.shape[0] // 2
        check_hash(compact[:half], f"{layer}.gate")
        check_hash(compact[half:], f"{layer}.up")
        original = restore(compact, 512).reshape(68, 80, 4, 512).transpose(0, 2, 1, 3).copy().reshape(272, 80, 8, 2, 8, 4)
        require(np.array_equal(original[:, :, :, 0].reshape(-1), gate), f"GATE round trip failed at layer {layer}")
        require(np.array_equal(original[:, :, :, 1].reshape(-1), up), f"UP round trip failed at layer {layer}")
        eligible = int(down.min()) >= 64 and int(down.max()) <= 127
        if eligible:
            packed_down = encode(down.reshape(-1, 256))
            require(np.array_equal(restore(packed_down, 256).reshape(-1), down), f"DOWN round trip failed at layer {layer}")
        else:
            packed_down = down
            fallback.append(layer)
        check_hash(packed_down, f"{layer}.down")
        logical_bytes += compact.nbytes + packed_down.nbytes
        if layer == 1:
            negative_controls(tiled, 512)
            negative_controls(down.reshape(-1, 256), 256)
    require(len(fallback) == 13, "expected 13 eight-bit DOWN banks for the pinned checkpoint")
    packed_banks = 192 - len(fallback)
    print(json.dumps({"banks_matching_native_hashes": 192, "eligible_gate_up": 128, "eligible_down": 64 - len(fallback),
                      "fallback_down_layers": fallback, "raw_scale_bytes": source_bytes, "native_layout_bytes": logical_bytes,
                      "duplicate_six_bit_storage_avoided_bytes": packed_banks * (17408 * 5120 // 16 * 3 // 4),
                      "range_mutation_detected_for_both": True, "packed_mutation_detected_for_both": True}, indent=2))


if __name__ == "__main__":
    main()

