#!/usr/bin/env python3
"""Turns the PPM pictures `amd-direct skin-view` wrote into PNG and an animated GIF.

    tools/skin_view_png.py <dir>

Every <name>.ppm in <dir> becomes <name>.png, except anim_<nnn>.ppm, which become the frames of
skin.gif in order. The PPM files are removed.
"""
import glob
import os
import sys

from PIL import Image

FRAME_MS = 120


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else "out/view/skin"
    anim = []
    for path in sorted(glob.glob(os.path.join(d, "*.ppm"))):
        name = os.path.basename(path)[:-4]
        with Image.open(path) as im:
            im.load()
            if name.startswith("anim_"):
                # No dithering: the pictures are points and text on a flat background.
                anim.append(im.quantize(colors=128, dither=Image.Dither.NONE))
            else:
                im.save(os.path.join(d, name + ".png"), optimize=True)
        os.remove(path)
    if anim:
        anim[0].save(os.path.join(d, "skin.gif"), save_all=True, append_images=anim[1:], duration=FRAME_MS, loop=0)
    print(f"{d}: {len(anim)} animation frames")


if __name__ == "__main__":
    main()
