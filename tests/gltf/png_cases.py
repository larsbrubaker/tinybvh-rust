"""Generate small PNG inputs. The pinned C++ decoder supplies expected pixels."""

import pathlib
import random
import struct
import sys
import zlib


def chunk(kind, data):
    return (struct.pack(">I", len(data)) + kind + data
            + struct.pack(">I", zlib.crc32(kind + data)))


ADAM7 = [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4),
         (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)]
FORMATS = [(0, [1, 2, 4, 8, 16], 1), (2, [8, 16], 3), (3, [1, 2, 4, 8], 1),
           (4, [8, 16], 2), (6, [8, 16], 4)]


def generate(rng, w, h, color, depth, channels, interlace):
    header = struct.pack(">IIBBBBB", w, h, depth, color, 0, 0, interlace)
    image = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
    if color == 3:
        image += chunk(b"PLTE", rng.randbytes(3 << depth))
        image += chunk(b"tRNS", rng.randbytes(1 << depth))
    if color in (0, 2):
        image += chunk(b"tRNS", b"\0\1" * channels)
    raw = bytearray()
    for x, y, dx, dy in (ADAM7 if interlace else [(0, 0, 1, 1)]):
        if x >= w:
            continue
        width = len(range(x, w, dx))
        for _ in range(y, h, dy):
            raw.append(rng.randrange(5))
            raw.extend(rng.randbytes((width * channels * depth + 7) // 8))
    encoded = zlib.compress(raw)
    return (image + chunk(b"IDAT", encoded[:3]) + chunk(b"IDAT", encoded[3:])
            + chunk(b"IEND", b""))


if __name__ == "__main__":
    root = pathlib.Path(sys.argv[1])
    root.mkdir()
    rng = random.Random(76)
    for c, depths, n in FORMATS:
        for d in depths:
            for inter in [0, 1]:
                for width, height in [(1, 1), (2, 3), (7, 8), (16, 11), (19, 21)]:
                    name = f"{c}-{d}-{inter}-{width}-{height}.png"
                    (root / name).write_bytes(generate(rng, width, height, c, d, n, inter))
