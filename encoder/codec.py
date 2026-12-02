"""CPU implementation of the ByteHinge v1 compact-320-tail4 packet format."""
import heapq
import struct

import numpy as np
from numba import njit, prange

SIZE = 17408 * 5120 // 16
LIMIT = 16
MAGIC = int.from_bytes(b"WHP2", "little")


def limited_lengths(hist, limit=LIMIT):
    """Binary package-merge. Each selected occurrence adds one bit to its leaf."""
    symbols = np.flatnonzero(hist)
    leaves = sorted((int(hist[s]), int(s)) for s in symbols)
    if len(leaves) > 1 << limit: raise ValueError("alphabet exceeds the code space")
    lengths = np.zeros(65536, np.uint8)
    if len(leaves) == 1:
        lengths[leaves[0][1]] = 1
        return lengths
    children = []
    level = leaves
    for _ in range(1, limit):
        bundles = []
        for left, right in zip(level[::2], level[1::2]):
            bundles.append((left[0] + right[0], 65536 + len(children)))
            children.append((left[1], right[1]))
        level = list(heapq.merge(leaves, bundles))
    queue = [node for _, node in level[:2 * len(leaves) - 2]]
    while queue:
        node = queue.pop()
        if node < 65536: lengths[node] += 1
        else: queue.extend(children[node - 65536])
    if sum(1 << (limit - int(lengths[s])) for s in symbols) != 1 << limit:
        raise RuntimeError("invalid bounded prefix code")
    return lengths


def codebook_hist(h, limit=LIMIT):
    lens = limited_lengths(h, limit)
    syms = np.flatnonzero(h)
    order = syms[np.lexsort((syms, lens[syms]))].astype("<u2")
    meta = np.zeros((17, 4), dtype="<u4")
    codes = np.zeros(65536, np.uint32)
    counts = np.bincount(lens[order], minlength=17)
    code = idx = 0
    for n in range(1, 17):
        code = (code + int(counts[n - 1])) << 1
        count = int(counts[n])
        meta[n] = (code, idx, count, (code + count) << (16 - n))
        codes[order[idx:idx + count]] = np.arange(code, code + count, dtype=np.uint32)
        idx += count
    return int(np.dot(h, lens[:len(h)].astype(np.int64))), codes, lens, order, meta


def paired(gate, up):
    a, b = (v.reshape(272, 80, 8, 8, 4) for v in (gate, up))
    return np.stack((a, b), axis=3).reshape(68, 4, 80, 512).transpose(0, 2, 1,
                                                                      3).copy().reshape(-1, 512)


@njit(parallel=True)
def pack_words(ids, steps, codes, lens, tail_rounds):
    suffix_bits = 4
    groups = ids.size * 2 // (32 * steps)
    half_steps = steps // 4
    capacity = steps // 4 + 2
    stream = np.empty((groups, 32 * capacity + tail_rounds), np.uint32)
    used = np.empty(groups, np.int32)
    for g in prange(groups):
        bits_per_half = np.zeros((half_steps, 32), np.uint8)
        by_lane = np.zeros((32, capacity), np.uint32)
        for lane in range(32):
            held = 0
            nw = 0
            word = np.uint64(0)
            for t in range(steps // 8):
                pos = (g * steps * 32 + t * 256 + lane * 8) // 2
                for j in range(4):
                    key = ids[pos + j]
                    n = int(lens[key])
                    word = (word << np.uint64(n)) | np.uint64(codes[key])
                    held += n
                    bits_per_half[t * 2 + j // 2, lane] += n
                    if held >= 32:
                        held -= 32
                        by_lane[lane, nw] = np.uint32(word >> np.uint64(held))
                        nw += 1
            if held:
                by_lane[lane, nw] = np.uint32(word << np.uint64(32 - held))
                nw += 1
        tiles = steps // 8
        body_tiles = tiles - tail_rounds
        avail = np.full(32, 32, np.int32)
        next_bit = np.full(32, 32, np.int32)
        for lane in range(32):
            stream[g, lane] = by_lane[lane, 0]
        pos = 32
        for half in range(body_tiles * 2):
            for lane in range(32):
                avail[lane] -= bits_per_half[half, lane]
                if avail[lane] < 32:
                    stream[g, pos] = by_lane[lane, next_bit[lane] // 32]
                    pos += 1
                    next_bit[lane] += 32
                    avail[lane] += 32
        chunks = 0
        per_word = 32 // suffix_bits
        mask = np.uint32((1 << suffix_bits) - 1)
        for t in range(body_tiles, tiles):
            for symbol in range(4):
                sizes = np.empty(32, np.int32)
                for lane in range(32):
                    at = (g * steps * 32 + t * 256 + lane * 8) // 2 + symbol
                    sizes[lane] = lens[ids[at]]
                for attempt in range(16 // suffix_bits):
                    added = False
                    for lane in range(32):
                        if avail[lane] >= sizes[lane]: continue
                        at = next_bit[lane]
                        word = by_lane[lane, at // 32]
                        value = (word >> np.uint32(32 - suffix_bits - at % 32)) & mask
                        slot = pos + chunks // per_word
                        if chunks % per_word == 0: stream[g, slot] = 0
                        stream[g, slot] |= value << np.uint32((chunks % per_word) * suffix_bits)
                        chunks += 1
                        avail[lane] += suffix_bits
                        next_bit[lane] += suffix_bits
                        added = True
                    if not added: break
                for lane in range(32):
                    avail[lane] -= sizes[lane]
        used[g] = pos + (chunks + per_word - 1) // per_word

    return stream, used


@njit(parallel=True)
def central_rows(a):
    """Four reversible row predictors: floor mean, median, shrunk mean and centre of a nine-code band."""
    rows, columns, lanes, width = a.shape
    out = np.empty((4, rows, lanes), np.uint8)
    global_mean = np.float64(a.sum()) / a.size
    for r in prange(rows):
        for lane in range(lanes):
            hist = np.zeros(256, np.int32)
            total = 0
            for c in range(columns):
                for x in range(width):
                    v = a[r, c, lane, x]
                    hist[v] += 1
                    total += int(v)
            count = columns * width
            mu = total / count
            out[0, r, lane] = int(mu)
            out[2, r, lane] = round(0.8 * mu + 0.2 * global_mean)
            seen = 0
            for k in range(256):
                seen += hist[k]
                if seen * 2 >= count:
                    out[1, r, lane] = k
                    break
            band = hist[:9].sum()
            best = band
            center = 4
            for k in range(9, 256):
                band += hist[k] - hist[k - 9]
                if band > best or (band == best and abs(k - 4 - mu) < abs(center - mu)):
                    best = band
                    center = k - 4
            out[3, r, lane] = center
    return out


def gu_options(gate, up):
    rows = []
    globals_ = []
    centered = []
    shifted = []
    for raw in (gate, up):
        a = raw.reshape(272, 80, 64, 4)
        row = np.rint(a.mean(axis=(1, 3))).astype(np.uint8)
        base = np.uint8(round(a.mean()))
        rows.append(row)
        globals_.append(base)
        centered.append((a - row[:, None, :, None]).ravel())
        shifted.append(raw - base)
    row_bias = np.stack([v.reshape(272, 8, 8) for v in rows], axis=2).reshape(272, 128)
    options = [(0, paired(gate, up).ravel(), [b"", b""]),
               (2, paired(*shifted).ravel(), [bytes(globals_), bytes(globals_)]),
               (1, paired(*centered).ravel(), [row_bias[:136].tobytes(), row_bias[136:].tobytes()])]
    a, b = (raw.reshape(272, 80, 64, 4) for raw in (gate, up))
    for left, right in zip(central_rows(a), central_rows(b)):
        bias = np.stack((left.reshape(272, 8, 8), right.reshape(272, 8, 8)),
                        axis=2).reshape(272, 128)
        values = paired((a - left[:, None, :, None]).ravel(), (b - right[:, None, :, None]).ravel())
        options.append((1, values.ravel(), [bias[:136].tobytes(), bias[136:].tobytes()]))
    return options


def make_packet(options):
    steps = 320
    limit = 16
    best = None
    for flavor, raw, row in options:
        ids = raw.view("<u2")
        cost, codes, lens, order, meta = codebook_hist(np.bincount(ids, minlength=65536), limit)
        score = cost + 8 * (len(row) + order.nbytes)
        if best is None or score < best[0]: best = score, flavor, ids, row, codes, lens, order, meta
    _, flavor, ids, row, codes, lens, order, meta = best
    minlen = int(lens[order].min())
    tail = (64 + 4 * minlen - 1) // (4 * minlen)
    data, sizes = pack_words(ids, steps, codes, lens, tail)
    if sizes.min() < 0: raise RuntimeError("terminal refill mask was too short")
    groups = len(sizes)
    symbols = 64 + meta.nbytes
    directory = (symbols + order.nbytes + 3) & ~3
    after = directory + 4 * (groups + 1)
    packet = bytearray(
        struct.pack("<16I", MAGIC, 3, SIZE, steps, groups, 64, directory, after if row else 0, 0,
                    len(order), symbols, tail, flavor, 0, 0, 0))
    packet.extend(meta.tobytes() + order.tobytes())
    packet.extend(bytes(directory - len(packet)) + bytes(4 * (groups + 1)) + row)
    packet.extend(bytes(-len(packet) % 4))
    offsets = []
    for w, n in zip(data, sizes):
        offsets.append(len(packet))
        packet.extend(w[:n].tobytes())
    offsets.append(len(packet))
    packet[directory:after] = np.asarray(offsets, "<u4").tobytes()
    return bytes(packet)


@njit
def pack_fields(vals, width):
    result = np.zeros((len(vals) * width + 31) // 32 + 1, np.uint32)
    for i in range(len(vals)):
        bit = i * width
        value = np.uint64(vals[i]) << np.uint64(bit & 31)
        result[bit // 32] |= np.uint32(value)
        result[bit // 32 + 1] |= np.uint32(value >> np.uint64(32))
    return result


def alphabet(symbols):
    vals = np.unique(symbols.view(np.uint8)).astype(np.int32)
    distance = np.diff(np.r_[vals, vals[0] + 256])
    base = int(vals[(int(np.argmax(distance)) + 1) % len(vals)])
    width = max(1, int(((vals - base) & 255).max()).bit_length())
    if width >= 8: return symbols.tobytes(), base, 8
    a = (symbols.astype(np.uint32) - base) & 255
    b = ((symbols.astype(np.uint32) >> 8) - base) & 255
    bits = pack_fields(a | (b << width), 2 * width).tobytes()
    return bits, base, width


def predictors(data):
    groups = np.frombuffer(data, np.uint8).reshape(-1, 64)
    desc = []
    payload = bytearray()
    for row in groups:
        base = int(row.min())
        delta = row - base
        bits = int(delta.max()).bit_length()
        desc.append((base << 24) | (bits << 20) | (len(payload) // 4))
        if bits: payload.extend(pack_fields(delta, bits)[:-1].tobytes())
    return np.asarray(desc, "<u4").tobytes() + payload + bytes(4)


def pack_metadata(packet, role):
    h = list(struct.unpack_from("<16I", packet))
    if h[1] != 3: raise ValueError("native prefix source required")
    source = np.frombuffer(packet, "<u2", h[9], h[10])
    book, base, width = alphabet(source)
    old_offsets = np.frombuffer(packet, "<u4", h[4] + 1, h[6]).astype(np.int64)
    if h[12] == 1:
        size = 5120 if role == "down" else 17408
        rows = predictors(packet[h[7]:h[7] + size])
    elif h[12] == 2:
        rows = packet[h[7]:h[7] + 2]
    else:
        rows = b""
    h[1] = 4
    h[13] = base | (width << 8)
    h[6] = (h[10] + len(book) + 3) & ~3
    after = h[6] + 4 * (h[4] + 1)
    h[7] = after if rows else 0
    first = (after + len(rows) + 3) & ~3
    output = bytearray(struct.pack("<16I", *h) + packet[64:h[10]] + book)
    output.extend(bytes(h[6] - len(output)))
    output.extend((old_offsets - old_offsets[0] + first).astype("<u4").tobytes() + rows)
    output.extend(bytes(first - len(output)) + packet[int(old_offsets[0]):])
    return output


def pack_directory(packet):
    h = list(struct.unpack_from("<16I", packet))
    if h[1] != 8: raise ValueError("expected a native bank with terminal word compression")
    start = h[6]
    count = h[4] + 1
    old_end = start + 4 * count
    offsets = np.frombuffer(packet, "<u4", count, start).astype(np.int64)
    new_end = start + 4 * ((20 * count + 31) // 32 + 1)
    shift = old_end - new_end
    words = (offsets - shift) // 4
    if np.any(offsets % 4) or min(words) < 0 or max(words) >= 1 << 20:
        raise ValueError("20-bit range")
    h[1] += 1
    h[14] = 20
    if h[7]: h[7] -= shift
    return struct.pack("<16I", *h) + packet[64:start] + pack_fields(words.astype("<u4"),
                                                                    20).tobytes() + packet[old_end:]
