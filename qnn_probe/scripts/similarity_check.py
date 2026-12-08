#!/usr/bin/env python3
"""Cosine-similarity sanity check between image and text embeddings (both [N,768] float32).

    python similarity_check.py img.f32 "cat,dog,car" txt.f32 "a photo of a cat,a photo of a dog,a photo of a car"

A functioning CLIP pair should rank the matching caption highest for each image.
Exit code 0 if every image's top-1 caption is the matching one, 1 otherwise.
"""
import sys

import numpy as np


def load(p):
    a = np.fromfile(p, dtype=np.float32).reshape(-1, 768)
    return a / np.linalg.norm(a, axis=1, keepdims=True)


img, names, txt, caps = sys.argv[1], sys.argv[2].split(","), sys.argv[3], sys.argv[4].split(",")
I, T = load(img), load(txt)
S = I @ T.T
print("cosine similarity (rows=images, cols=captions)")
print(" " * 8 + "".join(f"{c[-12:]:>14}" for c in caps))
for n, row in zip(names, S):
    print(f"{n:<8}" + "".join(f"{v:14.4f}" for v in row))
ok = all(int(np.argmax(r)) == i for i, r in enumerate(S))
print("top-1 matches the intended caption for every image:", ok)
sys.exit(0 if ok else 1)
