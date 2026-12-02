"""Prepare the two ByteHinge host modules for the pinned BLACKFURY family source."""
import argparse
import hashlib
import importlib.util
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
# Match by digest so an already renamed local checkout is also supported.
MODULES = {
    "ffn_scales.zig": ("eda46ef87f0c87f16de108670d45eacbab31fb49295b6734284e87ef8859ba43", 7832),
    "ffn_layout.zig": ("55f75aa2a3b3b7ff79fb4605296b3a198083322f52380d50df52b242e956e1b6", 14296),
}
IMAGES = {
    "ffn_scale_compute.cubin": ("0a213f141214e55ba9aedd8510cd0493242fe5268c686ecd0ad8259cfd67b9af", 178728),
    "gate_up_alias.cubin": ("90c48d42f7c47e97ab4d958cba539ab95f8fc1551ff650325cb0a32a26f2db1a", 9704),
    "down_scale_codec.cubin": ("7aeb5a39913ca6e9b4c29a7473a996ab91ad113cf5342632eb038877c1eb5600", 6504),
}
EXE_FIELDS = {
    "gate": (12643857, 18, "72a6c0f538fd2d5c6741bcb8af79e52d37ae4a56929ae0614d05ba0fa833f346"),
    "cluster": (12643930, 27, "049e9f1d4c52834c176d88211a5a9dd6eadfd9f9f61f0e5bd7452c9423faaf67"),
    "wh_gu_interleave.cubin": (62533104, 68992, "c73e38b90d4e20121c8d104075447a55d19a82d0b33ea85c24812c8f1a701dec"),
    "down_narrow.cubin": (62508400, 24696, "29b5dca0c7185f1261527aee3b0b36f79f4be74609109653a44247c4509c1510"),
}


def find_pinned(family, spec, suffix):
    digest, size = spec
    for p in family.glob("*" + suffix):
        if p.is_file() and p.stat().st_size == size and hashlib.sha256(p.read_bytes()).hexdigest() == digest:
            return p
    raise ValueError(f"{family}: missing pinned input {digest}")


def profile_key(module, typ, suffix, default):
    pattern = rf'environment\.read\(\s*{typ}\s*,\s*"(TF_LAB_[A-Z0-9_]+_{suffix})"\s*,\s*{default}\s*\)'
    keys = re.findall(pattern, module.read_text(encoding="utf-8"))
    if len(keys) != 1:
        raise ValueError(f"expected exactly one {typ} setting ending in {suffix}")
    return keys[0]


def unpack_exe(executable, bundle):
    spec = importlib.util.spec_from_file_location("extract_release", HERE.parent / "extract_release.py")
    extractor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(extractor)
    extractor.extract(executable, bundle)
    settings = {}
    with executable.open("rb") as stream:
        for name, (offset, length, digest) in EXE_FIELDS.items():
            stream.seek(offset)
            data = stream.read(length)
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"incorrect embedded field: {name}")
            if name.endswith(".cubin"):
                (bundle / name).write_bytes(data)
            else:
                settings[name] = data.decode("ascii")
    return settings["gate"], settings["cluster"]


def stage(family, destination, codecs=None, executable=None):
    destination = destination.resolve()
    if destination.exists() or (family and destination.is_relative_to(family.resolve())):
        raise ValueError("choose a new output directory outside the input family")
    modules = {}
    with TemporaryDirectory(dir=destination.parent) as tmp:
        bundle = Path(tmp) / "family"
        if executable:
            gate, cluster = unpack_exe(executable, bundle)
        else:
            family = family.resolve(strict=True)
            modules = {key: find_pinned(family, src, ".zig") for key, src in MODULES.items()}
            gate = profile_key(modules["ffn_scales.zig"], "u64", "GU", "0")
            cluster = profile_key(modules["ffn_layout.zig"], "bool", "FFN_CLUSTER", "false")
            bundle.mkdir()
            for name, src in IMAGES.items():
                shutil.copyfile(find_pinned(family, src, ".cubin"), bundle / name)
        bindings = (
            'const env = @import("sys").environment;\n'
            f'pub fn gateMode() !u64 {{ return env.read(u64, "{gate}", 0); }}\n'
            f'pub fn clusterEnabled() !bool {{ return env.read(bool, "{cluster}", false); }}\n'
        )
        (bundle / "ffn_profile.zig").write_text(bindings, encoding="utf-8", newline="\n")
        for name in MODULES:
            shutil.copyfile(HERE / name, bundle / name)
        for name, old in modules.items():
            if old.name != name:
                exports = ["State"] if name == "ffn_scales.zig" else ["Mode", "State", "tailWorkspace"]
                wrapper = "".join(f'pub const {sym} = @import("{name}").{sym};\n' for sym in exports)
                (bundle / old.name).write_text(wrapper, encoding="utf-8", newline="\n")
        if codecs is not None:
            for name in ("gate_up_alias.cubin", "down_scale_codec.cubin"):
                shutil.copyfile((codecs / name).resolve(strict=True), bundle / name)
        bundle.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--family", type=Path, help="pinned engine zig/src/families/qwen3_5 directory")
    group.add_argument("--release-exe", type=Path, help="published Windows v1.0.6 executable")
    parser.add_argument("--out", required=True, type=Path, help="new directory for the overlay")
    parser.add_argument("--codecs", type=Path, help="directory with rebuilt GATE/UP and DOWN scale images")
    options = parser.parse_args()
    stage(options.family, options.out, options.codecs, options.release_exe)
