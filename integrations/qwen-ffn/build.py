"""Build the two ByteHinge transition modules and their independent validation harness."""
import argparse
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SOURCES = ["gate_up_alias", "down_scale_codec", "validate_scales", "down_code_order"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nvcc", default="nvcc")
    parser.add_argument("--out", type=Path, default=HERE / "build")
    parser.add_argument("--test", action="store_true", help="build and run the GPU round-trip test")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    flags = [args.nvcc, "-std=c++17", "-O3", "-arch=sm_120a"]
    for name in SOURCES:
        subprocess.run([*flags, "--cubin", str(HERE / (name + ".cu")), "-o",
                        str(out / (name + ".cubin"))], check=True, cwd=out)
    if args.test:
        executable = out / ("test_ffn.exe" if sys.platform == "win32" else "test_ffn")
        files = [str(HERE / (name + ".cu")) for name in SOURCES]
        subprocess.run([*flags, *files, str(HERE / "test_ffn.cu"), "-o", str(executable)],
                       check=True, cwd=out)
        subprocess.run([str(executable)], check=True, cwd=out)


if __name__ == "__main__":
    main()

