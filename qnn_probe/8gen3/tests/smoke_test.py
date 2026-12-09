#!/usr/bin/env python3
"""Smoke test + latency benchmark for the UniFi CLIP API (stdlib only).

    python3 smoke_test.py --base http://100.66.243.44:8080 --images cat.jpg dog.jpg car.jpg
    # optional: --ref-text txt.f32 --ref-image img.f32   (qnn-net-run reference embeddings, rows = cat,dog,car)

Checks: /health, text embeddings, image embeddings (raw upload + JSON), /v1/match, /v1/classify
(each image must be classified as its file-name stem) and prints per-call latency.
"""
import argparse
import base64
import json
import math
import os
import struct
import sys
import time
import urllib.request


def call(base, path, obj=None, raw=None, ctype=None, key=None):
    h = {}
    if key:
        h["Authorization"] = "Bearer " + key
    if raw is not None:
        data, h["Content-Type"] = raw, ctype
    elif obj is not None:
        data, h["Content-Type"] = json.dumps(obj).encode(), "application/json"
    else:
        data = None
    t = time.time()
    with urllib.request.urlopen(urllib.request.Request(base + path, data, h), timeout=120) as r:
        out = json.load(r)
    return out, (time.time() - t) * 1000


def cos(a, b):
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(x * x for x in b))
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


def load_ref(path):
    b = open(path, "rb").read()
    v = struct.unpack("<%df" % (len(b) // 4), b)
    return [v[i:i + 768] for i in range(0, len(v), 768)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8080")
    ap.add_argument("--images", nargs="+", required=True, help="files named <label>.jpg")
    ap.add_argument("--key")
    ap.add_argument("--ref-text")
    ap.add_argument("--ref-image")
    ap.add_argument("--iters", type=int, default=10)
    a = ap.parse_args()
    ok = True
    labels = [os.path.splitext(os.path.basename(p))[0] for p in a.images]
    blobs = [open(p, "rb").read() for p in a.images]
    b64 = [base64.b64encode(b).decode() for b in blobs]

    h, ms = call(a.base, "/health")
    print("health:", h, "(%.0f ms)" % ms)

    t, ms = call(a.base, "/v1/embeddings/text", {"texts": ["a photo of a " + l for l in labels]}, key=a.key)
    print("text x%d: server %.1f ms, wall %.1f ms, dim %d" % (len(labels), t["latency_ms"], ms, t["dim"]))
    if a.ref_text:
        for i, r in enumerate(load_ref(a.ref_text)[:len(labels)]):
            c = cos(r, t["data"][i]["embedding"])
            print("  text[%d] cosine vs reference: %.6f" % (i, c))
            ok &= c > 0.999

    im, ms = call(a.base, "/v1/embeddings/image", raw=blobs[0], ctype="image/jpeg", key=a.key)
    print("image (raw upload): server %.1f ms, wall %.1f ms" % (im["latency_ms"], ms))
    im, ms = call(a.base, "/v1/embeddings/image", {"images": b64}, key=a.key)
    print("image x%d (json): server %.1f ms, wall %.1f ms" % (len(b64), im["latency_ms"], ms))
    if a.ref_image:
        for i, r in enumerate(load_ref(a.ref_image)[:len(b64)]):
            c = cos(r, im["data"][i]["embedding"])
            print("  image[%d] cosine vs reference: %.6f" % (i, c))
            ok &= c > 0.999

    m, ms = call(a.base, "/v1/match", {"images": b64, "texts": ["a photo of a " + l for l in labels]}, key=a.key)
    best = m["best_text_per_image"]
    print("match: best text per image", best, "(expect %s)" % list(range(len(labels))), "server %.1f ms" % m["latency_ms"])
    ok &= best == list(range(len(labels)))

    c, ms = call(a.base, "/v1/classify", {"images": b64, "labels": labels, "top_k": 1}, key=a.key)
    got = [r[0]["label"] for r in c["results"]]
    print("classify:", got, "(expect %s)" % labels, "server %.1f ms" % c["latency_ms"])
    ok &= got == labels

    lat = []
    for _ in range(a.iters):
        r, ms = call(a.base, "/v1/embeddings/image", raw=blobs[0], ctype="image/jpeg", key=a.key)
        lat.append((r["latency_ms"], ms))
    print("single image x%d: server mean %.1f ms (min %.1f), wall mean %.1f ms" % (
        a.iters, sum(x for x, _ in lat) / len(lat), min(x for x, _ in lat), sum(y for _, y in lat) / len(lat)))
    ts = []
    for i in range(a.iters):
        r, ms = call(a.base, "/v1/embeddings/text", {"texts": ["bench text %d %f" % (i, time.time())]}, key=a.key)
        ts.append(r["latency_ms"])
    print("single uncached text x%d: server mean %.1f ms" % (a.iters, sum(ts) / len(ts)))
    print("RESULT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
