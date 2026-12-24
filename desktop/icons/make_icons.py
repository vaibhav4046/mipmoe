"""Draw icon.svg (one rounded <rect> and some <polygon>s) into icon.ico and icon.png. Standard library only."""
import struct
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path

HERE = Path(__file__).parent
SAMPLES = 4                             # per pixel and axis, for smooth edges
ICO_SIZES = (32, 16, 24, 48, 64, 256)   # Tauri takes the first one for the window


def shapes():
    for node in ET.parse(HERE / "icon.svg").getroot():
        colour = bytes.fromhex(node.get("fill")[1:]) + b"\xff"
        if node.tag.endswith("rect"):
            size, radius = float(node.get("width")), float(node.get("rx"))

            def inside(x, y, size=size, radius=radius):
                dx, dy = max(radius - x, x - size + radius, 0), max(radius - y, y - size + radius, 0)
                return 0 <= x <= size and 0 <= y <= size and dx * dx + dy * dy <= radius * radius
        else:
            points = [tuple(map(float, pair.split(","))) for pair in node.get("points").split()]

            def inside(x, y, points=points):
                hit = False
                for (ax, ay), (bx, by) in zip(points, points[1:] + points[:1]):
                    if (ay > y) != (by > y) and x < ax + (y - ay) * (bx - ax) / (by - ay):
                        hit = not hit
                return hit
        yield inside, colour


def png(size: int) -> bytes:
    drawn = list(shapes())[::-1]        # the last shape is on top
    clear = b"\0\0\0\0"
    rows = bytearray()
    for row in range(size):
        rows.append(0)                  # PNG filter: none
        for column in range(size):
            total = [0, 0, 0, 0]
            for i in range(SAMPLES * SAMPLES):
                x = (column + (i % SAMPLES + 0.5) / SAMPLES) * 64 / size
                y = (row + (i // SAMPLES + 0.5) / SAMPLES) * 64 / size
                colour = next((c for inside, c in drawn if inside(x, y)), clear)
                total = [t + c for t, c in zip(total, colour)]
            alpha = total[3] // 255     # samples that hit a shape
            rows += bytes((*(t // alpha if alpha else 0 for t in total[:3]), total[3] // (SAMPLES * SAMPLES)))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(bytes(rows), 9)) + chunk(b"IEND", b"")


def main() -> None:
    images = [png(size) for size in ICO_SIZES]
    out, offset = bytearray(struct.pack("<HHH", 0, 1, len(images))), 6 + 16 * len(images)
    for size, image in zip(ICO_SIZES, images):
        out += struct.pack("<BBBBHHII", size % 256, size % 256, 0, 0, 1, 32, len(image), offset)
        offset += len(image)
    (HERE / "icon.ico").write_bytes(bytes(out) + b"".join(images))
    (HERE / "icon.png").write_bytes(png(256))


if __name__ == "__main__":
    main()
