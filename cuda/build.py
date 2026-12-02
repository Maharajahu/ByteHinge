"""Build the release CUDA entry point with NVIDIA nvcc on a configured toolchain."""
import argparse
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nvcc", default="nvcc", help="nvcc command or absolute path")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    output = root / "build" / "bytehinge.cubin"
    output.parent.mkdir(exist_ok=True)
    subprocess.run([args.nvcc, "-std=c++17", "-O3", "--cubin", "-arch=sm_120a",
                    "--entries", "tail4_3072_bank", str(root/"suffix.cu"),
                    "-o", str(output)], check=True)
    print(output)


if __name__ == "__main__":
    main()
