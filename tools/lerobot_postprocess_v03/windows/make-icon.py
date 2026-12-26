"""Build the Windows executable and application icon."""

import sys
from pathlib import Path

from PIL import Image, ImageDraw


def save_icon(path: Path) -> None:
    icon = Image.new("RGBA", (256, 256))
    draw = ImageDraw.Draw(icon)
    draw.rounded_rectangle((6, 6, 249, 249), radius=60, fill="#65e5c5")
    for x in (48, 208):
        for y in (56, 200):
            draw.line(
                ((x + (32 if x < 128 else -32), y), (x, y), (x, y + (31 if y < 128 else -31))),
                fill="#102d31",
                width=14,
                joint="curve",
            )
    draw.line(
        ((45, 130), (95, 130), (118, 95), (148, 165), (171, 130), (211, 130)),
        fill="#102d31",
        width=15,
        joint="curve",
    )
    icon.save(path, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])


if __name__ == "__main__":
    save_icon(Path(sys.argv[1]))
