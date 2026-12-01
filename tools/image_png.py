#!/usr/bin/env python3
"""Turns the PPM pictures of `amd-direct image-view` into captioned PNG files.

    tools/image_png.py <captions.tsv> [--remove]

The list has one line per picture: group, role, PPM file, caption (tab separated). Per picture
a PNG of the same pixels with its caption underneath is written beside the PPM, and a 640x360
version if the picture has another size. Per group a sheet of all its pictures, each 640x360,
is written as <group>_sheet.png. --remove deletes the PPM files afterwards.
"""
import os
import sys
import textwrap

from PIL import Image, ImageDraw, ImageFont

VIEW = (640, 360)
ORDER = ["input", "native", "emulator", "difference"]
TITLE = {
    "input": "what the program reads",
    "native": "native: PS5 code on the iGPU",
    "emulator": "the emulator's result",
    "difference": "difference",
}


def font():
    try:
        return ImageFont.load_default(size=13)
    except TypeError:
        return ImageFont.load_default()


FONT = font()


def text_height(lines):
    box = FONT.getbbox("Ag")
    return (box[3] - box[1] + 5) * lines + 8


def wrap(caption, width):
    per_line = max(20, int(width / FONT.getlength("n")))
    return textwrap.wrap(caption, per_line) or [""]


def captioned(picture, caption):
    """The picture with its caption on a strip below it."""
    lines = wrap(caption, picture.width - 8)
    strip = text_height(len(lines))
    out = Image.new("RGB", (picture.width, picture.height + strip), (24, 24, 28))
    out.paste(picture, (0, 0))
    draw = ImageDraw.Draw(out)
    step = (strip - 8) // len(lines)
    for k, line in enumerate(lines):
        draw.text((4, picture.height + 4 + k * step), line, fill=(230, 230, 230), font=FONT)
    return out


def fitted(picture):
    """640x360: smoothed when made smaller, exact pixels when made larger."""
    if picture.size == VIEW:
        return picture
    smaller = picture.width > VIEW[0] or picture.height > VIEW[1]
    return picture.resize(VIEW, Image.LANCZOS if smaller else Image.NEAREST)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 1:
        sys.exit(__doc__)
    remove = "--remove" in sys.argv
    groups = {}
    written = 0
    for line in open(args[0], encoding="utf-8"):
        fields = line.rstrip("\n").split("\t")
        if len(fields) != 4:
            continue
        group, role, path, caption = fields
        picture = Image.open(path).convert("RGB")
        picture.load()
        base = os.path.splitext(path)[0]
        captioned(picture, caption).save(base + ".png")
        written += 1
        if picture.size != VIEW:
            size = f"{picture.width}x{picture.height} shown at {VIEW[0]}x{VIEW[1]}. "
            captioned(fitted(picture), size + caption).save(base + "_640x360.png")
            written += 1
        groups.setdefault(group, {})[role] = (fitted(picture), caption, picture.size, os.path.dirname(path))
        if remove:
            os.remove(path)
    for group, roles in groups.items():
        present = [r for r in ORDER if r in roles]
        columns = 2 if len(present) > 2 else len(present)
        rows = (len(present) + columns - 1) // columns
        head = text_height(1)
        note = roles.get("difference", roles[present[0]])[1]
        lines = wrap(note, columns * VIEW[0] - 8)
        foot = text_height(len(lines))
        sheet = Image.new("RGB", (columns * VIEW[0], rows * (VIEW[1] + head) + foot), (24, 24, 28))
        draw = ImageDraw.Draw(sheet)
        for k, role in enumerate(present):
            picture, _, size, _ = roles[role]
            x, y = (k % columns) * VIEW[0], (k // columns) * (VIEW[1] + head)
            draw.text((x + 4, y + 4), f"{TITLE[role]} ({size[0]}x{size[1]})", fill=(255, 220, 140), font=FONT)
            sheet.paste(picture, (x, y + head))
        step = (foot - 8) // len(lines)
        for k, line in enumerate(lines):
            draw.text((4, rows * (VIEW[1] + head) + 4 + k * step), line, fill=(230, 230, 230), font=FONT)
        sheet.save(os.path.join(roles[present[0]][3], group + "_sheet.png"))
        written += 1
    print(f"{written} PNG files written")


if __name__ == "__main__":
    main()
