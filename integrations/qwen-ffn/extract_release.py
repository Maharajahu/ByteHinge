"""Extract the FFN modules from the pinned, publicly distributed Windows executable."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
OUTPUTS = {
    "gate_up": "gate_up_alias.cubin",
    "down": "down_scale_codec.cubin",
    "down_code": "ffn_pair.cubin",
    "range_check": "ffn_scale_compute.cubin",
}


def extract(executable, output):
    release = json.loads((ROOT / "provenance.json").read_bytes())
    executable = Path(executable)
    output = Path(output).resolve()
    if output.exists():
        raise ValueError("select a new output directory")
    with executable.open("rb") as stream:
        digest = hashlib.sha256()
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
        if digest.hexdigest() != release["shipping_executable_sha256"]:
            raise ValueError("expected the published BLACKFURY Exact v1.0.6 Windows executable")
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as temporary:
            staged = Path(temporary) / "images"
            staged.mkdir()
            for role, filename in OUTPUTS.items():
                row = release["image_evidence"][role]
                stream.seek(row["shipping_image_offset_in_executable"])
                image = stream.read(row["shipping_image_bytes"])
                if len(image) != row["shipping_image_bytes"] or hashlib.sha256(image).hexdigest() != row["shipping_image_sha256"]:
                    raise ValueError("release image verification failed for " + filename)
                (staged / filename).write_bytes(image)
            staged.rename(output)
    return {role: output / filename for role, filename in OUTPUTS.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-exe", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path, help="new output directory")
    args = parser.parse_args()
    for role, path in extract(args.release_exe, args.out).items():
        print(role, path)

