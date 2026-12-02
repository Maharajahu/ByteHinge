"""Activate a canonical compact-320-tail4 archive and verify all 192 native GPU banks."""
import argparse
import ctypes as C
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import statistics
import struct
import time


ROOT = Path(__file__).resolve().parent
ARCHIVE_SHA256 = "db5620e2e08852a882947b625151ef8911c248708aadb8fa562e641d759259d6"
ARCHIVE_BYTES = 524281636
NATIVE_BYTES = 820264960
RAW_BANK_BYTES = 5570560
WARPS = 24


def read_archive(path, index_path):
    """Only the pinned v1 archive may reach the SM120a decoder."""
    if path.stat().st_size != ARCHIVE_BYTES:
        raise ValueError("archive length differs from ByteHinge v1")
    archive = path.read_bytes()
    if hashlib.sha256(archive).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("archive SHA-256 differs from ByteHinge v1")
    index = json.loads(index_path.read_bytes())
    if index["format"] != "compact-320-tail4" or index["sha256"] != ARCHIVE_SHA256:
        raise ValueError("index identifies another profile or archive")
    if index["aligned_file_bytes"] != ARCHIVE_BYTES or len(index["banks"]) != 192:
        raise ValueError("incorrect archive size or bank count in index")
    rows = json.loads((ROOT / "native-banks.json").read_bytes())
    directory = bytearray()
    max_table = 0
    for i, (name, source, stored, output, length, _) in enumerate(rows):
        layer, role = divmod(i, 3)
        bank = index["banks"][name]
        if (source, stored) != (bank["offset"], bank["length"]):
            raise ValueError(f"index bank boundary differs at {name}")
        packet = memoryview(archive)[source:source+stored]
        if hashlib.sha256(packet).hexdigest() != bank["sha256"]:
            raise ValueError(f"index bank digest differs at {name}")
        cut, = struct.unpack_from("<I", packet, 64 + 11*16 + 12)
        slots = (cut >> 5) + 65536 - cut
        max_table = max(max_table, (slots + 31) & ~31)
        if role < 2:
            first, second = rows[3*layer][3], rows[3*layer+1][3]
            kind, tiles = role+1, 80
        else:
            first, second = output, 0
            kind, tiles = (0 if length == RAW_BANK_BYTES else 3), 272
        directory.extend(struct.pack("<6I", source, first, second, kind, tiles, 0))
    directory_at = (len(archive)+255) & ~255
    shared = 4 * (68+max_table) + WARPS * 3072
    return archive, rows, bytes(directory), directory_at, shared


class Cuda:
    """CUDA Driver API. The context is isolated to this command's process."""
    def __init__(self):
        self.lib = C.WinDLL("nvcuda.dll") if os.name == "nt" else C.CDLL("libcuda.so.1")

    def call(self, name, *args):
        status = getattr(self.lib, name)(*args)
        if status:
            detail = C.c_char_p()
            self.lib.cuGetErrorName(status, C.byref(detail))
            raise RuntimeError(f"{name}: {(detail.value or str(status).encode()).decode()}")

    def handle(self, name, *args):
        value = C.c_void_p()
        self.call(name, C.byref(value), *args)
        return value

    def allocate(self, size, resources):
        value = C.c_uint64()
        self.call("cuMemAlloc_v2", C.byref(value), C.c_size_t(size))
        resources.callback(self.call, "cuMemFree_v2", value)
        return value


def verify(archive_path, index_path, module_path, ordinal, repeats):
    archive, rows, directory, directory_at, shared = read_archive(archive_path, index_path)
    gpu = Cuda()
    gpu.call("cuInit", 0)
    device = C.c_int()
    gpu.call("cuDeviceGet", C.byref(device), ordinal)
    major, minor = C.c_int(), C.c_int()
    for number, result in ((75,major),(76,minor)):
        gpu.call("cuDeviceGetAttribute", C.byref(result), number, device)
    if (major.value, minor.value) != (12,0):
        raise ValueError("this release kernel requires an SM120a device")
    with ExitStack() as resources:
        ctx = gpu.handle("cuDevicePrimaryCtxRetain", device)
        resources.callback(gpu.call, "cuDevicePrimaryCtxRelease_v2", device)
        gpu.call("cuCtxSetCurrent", ctx)
        module = gpu.handle("cuModuleLoad", os.fsencode(module_path.resolve()))
        resources.callback(gpu.call, "cuModuleUnload", module)
        fn = gpu.handle("cuModuleGetFunction", module, b"tail4_3072_bank")
        gpu.call("cuFuncSetAttribute", fn, 8, shared)
        stream = gpu.handle("cuStreamCreate", 1)
        resources.callback(gpu.call, "cuStreamDestroy_v2", stream)
        source = gpu.allocate(directory_at+len(directory), resources)
        guard = 256
        allocation = gpu.allocate(NATIVE_BYTES+2*guard, resources)
        dest = C.c_uint64(allocation.value+guard)
        meta = C.c_uint64(source.value+directory_at)
        start_upload = time.perf_counter()
        for ptr, data in ((source, archive), (meta, directory)):
            gpu.call("cuMemcpyHtoD_v2", ptr, C.c_char_p(data), C.c_size_t(len(data)))
        gpu.call("cuMemsetD8_v2", allocation, 0xA5, C.c_size_t(NATIVE_BYTES+2*guard))
        gpu.call("cuCtxSynchronize")
        upload_ms = (time.perf_counter()-start_upload)*1000
        args = (C.c_void_p * 3)(*(C.addressof(p) for p in (source, dest, meta)))
        events = [gpu.handle("cuEventCreate", 0) for _ in range(2)]
        for event in events:
            resources.callback(gpu.call, "cuEventDestroy_v2", event)
        timings = []
        pages = (RAW_BANK_BYTES // (32*320) + WARPS-1)//WARPS
        for _ in range(repeats):
            gpu.call("cuEventRecord", events[0], stream)
            gpu.call("cuLaunchKernel", fn, pages, 192, 1, WARPS*32, 1, 1, shared, stream, args, None)
            gpu.call("cuEventRecord", events[1], stream)
            gpu.call("cuEventSynchronize", events[1])
            elapsed = C.c_float()
            gpu.call("cuEventElapsedTime", C.byref(elapsed), *events)
            timings.append(elapsed.value)
        buffer = C.create_string_buffer(RAW_BANK_BYTES)
        for _, _, _, at, length, expected in rows:
            gpu.call("cuMemcpyDtoH_v2", buffer, C.c_uint64(dest.value+at), C.c_size_t(length))
            if hashlib.sha256(memoryview(buffer)[:length]).hexdigest() != expected:
                raise AssertionError(f"native hash mismatch at output offset {at}")
        for at in (allocation.value, dest.value + NATIVE_BYTES):
            gpu.call("cuMemcpyDtoH_v2", buffer, C.c_uint64(at), C.c_size_t(guard))
            if buffer[:guard] != bytes([0xA5])*guard:
                raise AssertionError("output guard changed")
    return {"banks_verified":len(rows), "archive_bytes":ARCHIVE_BYTES, "native_bytes":NATIVE_BYTES,
            "setup_copy_and_init_ms":upload_ms,"first_activation_ms":timings[0],
            "repeated_median_ms":statistics.median(timings[1:]) if repeats>1 else None,
            "gpu_activation_ms":timings}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("index", type=Path)
    p.add_argument("--cubin", type=Path, default=ROOT/"build"/"bytehinge.cubin")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--repeats", type=int, default=5)
    args = p.parse_args()
    if args.repeats < 1:
        p.error("--repeats must be positive")
    print(json.dumps(verify(args.archive, args.index, args.cubin, args.device, args.repeats), indent=2))


if __name__ == "__main__":
    main()
