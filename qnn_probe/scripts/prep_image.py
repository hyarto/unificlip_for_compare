#!/usr/bin/env python3
"""Preprocess an image for the `clip-vision` graph (pixel_values, FP32, NHWC [1,224,224,3]).

Mirrors the firmware's model_configs/clip_vision.json:
  resize_mode = aspect_ratio_pad (letterbox, pad_value 0), RGB,
  mean = [122.77, 116.75, 104.09], std = [68.5, 66.63, 70.32]  (0..255 domain), transpose=false

ASSUMPTION: the letterbox is centred and padded with raw pixel value 0 *before* normalisation.
The firmware's exact padding placement is not documented in the metadata.

    python prep_image.py cat.jpg cat.f32
"""
import sys

import numpy as np
from PIL import Image

MEAN = np.array([122.77, 116.75, 104.09], dtype=np.float32)
STD = np.array([68.5, 66.63, 70.32], dtype=np.float32)


def prep(path, size=224):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = size / max(w, h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    im = im.resize((nw, nh), Image.BICUBIC)
    canvas = np.zeros((size, size, 3), dtype=np.float32)
    ox, oy = (size - nw) // 2, (size - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = np.asarray(im, dtype=np.float32)
    return ((canvas - MEAN) / STD).astype(np.float32)[None]  # NHWC


if __name__ == "__main__":
    prep(sys.argv[1]).tofile(sys.argv[2])
