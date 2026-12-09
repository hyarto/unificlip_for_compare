#!/usr/bin/env python3
"""UniFi CLIP (UNVR-AI8 6.0.11 QNN context binaries) inference on a Snapdragon 8 Gen 3 (HTP v75) device.

Runs the two extracted context binaries on the real Hexagon NPU through the device's own
`qnn-net-run` + QAIRT 2.52 HTP backend.  Only the Python standard library + Pillow are needed
(no numpy / ftfy / regex), so it runs directly on the device.

    # image <-> text matching (cosine similarity matrix)
    ./unifyclip_8gen3.py match --images cat.jpg dog.jpg car.jpg \
                               --texts "a photo of a cat" "a photo of a dog" "a photo of a car"

    # just embeddings (writes a JSON file: {"texts":[[768 floats]...]})
    ./unifyclip_8gen3.py text  "a photo of a cat" --out txt.json
    ./unifyclip_8gen3.py image cat.jpg --out img.json

Environment (defaults match the test device):
    UNIFYCLIP_MODELS   dir with TextEncoder.bin + SmartDetect_encoder.bin   (/data/local/tmp/unifyclip)
    QNN_LIB_DIR        dir with libQnnHtp.so + libQnnHtpV75Stub.so (QAIRT>=2.38) (/data/local/tmp/yolo26/q252/lib)
    QNN_SKEL_DIR       dir with libQnnHtpV75Skel.so                              (/data/local/tmp/yolo26/q252/skel)
    QNN_NET_RUN        qnn-net-run binary                                         (qnn-net-run from PATH)
    PYTHONPATH         must contain Pillow (e.g. /data/local/tmp/vlproxy/pylibs on the test device)

Models (from the prerelease unvr-ai8-6.0.11-clip-qnn-1.0.5):
    TextEncoder.bin         input_ids INT32[1,77], attention_mask INT32[1,77] -> output FP32[1,768]
    SmartDetect_encoder.bin pixel_values FP32[1,224,224,3] NHWC              -> output FP32[1,768]
Assumptions (same as the x86 probe, not documented by the firmware): letterbox is centred and padded
with raw pixel 0 before normalisation; attention_mask = 1 up to and including the first EOT.
"""
import argparse
import array
import gzip
import html
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from functools import lru_cache

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.environ.get("UNIFYCLIP_MODELS", "/data/local/tmp/unifyclip")
QNN_LIB = os.environ.get("QNN_LIB_DIR", "/data/local/tmp/yolo26/q252/lib")
QNN_SKEL = os.environ.get("QNN_SKEL_DIR", "/data/local/tmp/yolo26/q252/skel")
QNN_NET_RUN = os.environ.get("QNN_NET_RUN", "qnn-net-run")
VOCAB = os.path.join(HERE, "bpe_simple_vocab_16e6.txt.gz")  # from openai/CLIP (MIT)

DIM = 768
CTX = 77
EOT = 49407

# --------------------------------------------------------------------------- tokenizer
try:  # optional, exact CLIP behaviour
    import regex as _re
    import ftfy
    _PAT = _re.compile(r"<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+",
                       _re.IGNORECASE)
    _fix = ftfy.fix_text
except Exception:  # stdlib approximation of \p{L}/\p{N}
    _PAT = re.compile(r"<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[^\W\d_]+|\d|(?:[^\s\w]|_)+",
                      re.IGNORECASE)
    _fix = lambda s: s


@lru_cache()
def _b2u():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


class Tokenizer:
    def __init__(self, path=VOCAB):
        merges = gzip.open(path).read().decode("utf-8").split("\n")[1:49152 - 256 - 2 + 1]
        merges = [tuple(m.split()) for m in merges]
        vocab = list(_b2u().values())
        vocab += [v + "</w>" for v in vocab]
        vocab += ["".join(m) for m in merges]
        vocab += ["<|startoftext|>", "<|endoftext|>"]
        self.enc = dict(zip(vocab, range(len(vocab))))
        self.ranks = dict(zip(merges, range(len(merges))))
        self.cache = {}
        self.sot, self.eot = self.enc["<|startoftext|>"], self.enc["<|endoftext|>"]

    def _bpe(self, tok):
        if tok in self.cache:
            return self.cache[tok]
        word = tuple(tok[:-1]) + (tok[-1] + "</w>",)
        while len(word) > 1:
            pairs = {(a, b) for a, b in zip(word, word[1:])}
            best = min(pairs, key=lambda p: self.ranks.get(p, float("inf")))
            if best not in self.ranks:
                break
            out, i = [], 0
            while i < len(word):
                if i < len(word) - 1 and (word[i], word[i + 1]) == best:
                    out.append(word[i] + word[i + 1])
                    i += 2
                else:
                    out.append(word[i])
                    i += 1
            word = tuple(out)
        self.cache[tok] = word
        return word

    def encode(self, text):
        text = html.unescape(html.unescape(_fix(text)))
        text = re.sub(r"\s+", " ", text).strip().lower()
        ids = []
        for t in _PAT.findall(text):
            t = "".join(_b2u()[b] for b in t.encode("utf-8"))
            ids.extend(self.enc[p] for p in self._bpe(t))
        return [self.sot] + ids[:CTX - 2] + [self.eot]


# --------------------------------------------------------------------------- image preprocessing
MEAN = (122.77, 116.75, 104.09)
STD = (68.5, 66.63, 70.32)
_LUT = [[(v - MEAN[c]) / STD[c] for v in range(256)] for c in range(3)]


FAST_NORM = None  # optional hook: fn(raw_rgb_bytes, MEAN, STD) -> float32 bytes (set by the resident API server)


def prep_image(path, size=224):
    """letterbox (centred, pad 0) -> RGB -> (x-mean)/std -> float32 NHWC bytes"""
    from PIL import Image
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = size / max(w, h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    im = im.resize((nw, nh), Image.BICUBIC)
    canvas = Image.new("RGB", (size, size), (0, 0, 0))
    canvas.paste(im, ((size - nw) // 2, (size - nh) // 2))
    raw = canvas.tobytes()
    if FAST_NORM is not None and sys.byteorder == "little":
        return FAST_NORM(raw, MEAN, STD)
    out = array.array("f", [0.0]) * (size * size * 3)
    for c in range(3):
        lut = _LUT[c]
        out[c::3] = array.array("f", [lut[v] for v in raw[c::3]])
    if sys.byteorder != "little":
        out.byteswap()
    return out.tobytes()


# --------------------------------------------------------------------------- qnn-net-run
def _check():
    for f in ("TextEncoder.bin", "SmartDetect_encoder.bin"):
        if not os.path.isfile(os.path.join(MODELS, f)):
            sys.exit(f"missing {f} in {MODELS} (set UNIFYCLIP_MODELS)")
    if not os.path.isfile(os.path.join(QNN_LIB, "libQnnHtp.so")):
        sys.exit(f"libQnnHtp.so not found in {QNN_LIB} (set QNN_LIB_DIR)")
    if not (shutil.which(QNN_NET_RUN) or os.path.isfile(QNN_NET_RUN)):
        sys.exit("qnn-net-run not found (set QNN_NET_RUN)")


def run_graph(model, samples, verbose=False):
    """samples: list of dict(input_name -> bytes). Returns (list of 768-float lists, seconds)."""
    _check()
    tmp = tempfile.mkdtemp(prefix="unifyclip_")
    try:
        lines = []
        for i, s in enumerate(samples):
            parts = []
            for name, data in s.items():
                p = os.path.join(tmp, f"{name}_{i}.raw")
                with open(p, "wb") as f:
                    f.write(data)
                parts.append(f"{name}:={p}")
            lines.append(" ".join(parts))
        lst = os.path.join(tmp, "input_list.txt")
        with open(lst, "w") as f:
            f.write("\n".join(lines) + "\n")
        out = os.path.join(tmp, "out")
        env = dict(os.environ)
        env["LD_LIBRARY_PATH"] = QNN_LIB + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
        env["ADSP_LIBRARY_PATH"] = f"{QNN_SKEL};/usr/lib/rfsa/adsp;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp"
        cmd = [QNN_NET_RUN, "--retrieve_context", os.path.join(MODELS, model),
               "--backend", os.path.join(QNN_LIB, "libQnnHtp.so"),
               "--input_list", lst, "--use_native_input_files", "--output_dir", out, "--log_level", "info"]
        t0 = time.time()
        r = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           universal_newlines=True, cwd=tmp)
        dt = time.time() - t0
        if verbose or r.returncode != 0:
            sys.stderr.write(r.stdout)
        if r.returncode != 0:
            sys.exit("qnn-net-run failed rc=%d" % r.returncode)
        embs = []
        for i in range(len(samples)):
            with open(os.path.join(out, f"Result_{i}", "output.raw"), "rb") as f:
                b = f.read()
            embs.append(list(struct.unpack(f"<{DIM}f", b)))
        return embs, dt
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def encode_texts(texts, verbose=False):
    tk = Tokenizer()
    samples = []
    for t in texts:
        ids = tk.encode(t)
        eot = ids.index(EOT)
        mask = [1 if k <= eot else 0 for k in range(CTX)]
        ids = ids + [0] * (CTX - len(ids))
        samples.append({"input_ids": struct.pack(f"<{CTX}i", *ids), "attention_mask": struct.pack(f"<{CTX}i", *mask)})
    return run_graph("TextEncoder.bin", samples, verbose)


def encode_images(paths, verbose=False):
    return run_graph("SmartDetect_encoder.bin", [{"pixel_values": prep_image(p)} for p in paths], verbose)


def cos(a, b):
    d = sum(x * y for x, y in zip(a, b))
    return d / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


# --------------------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-v", "--verbose", action="store_true", help="print full qnn-net-run log")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("text"); p.add_argument("texts", nargs="+"); p.add_argument("--out")
    p = sub.add_parser("image"); p.add_argument("images", nargs="+"); p.add_argument("--out")
    p = sub.add_parser("match"); p.add_argument("--images", nargs="+", required=True)
    p.add_argument("--texts", nargs="+", required=True)
    a = ap.parse_args()

    if a.cmd in ("text", "image"):
        key = "texts" if a.cmd == "text" else "images"
        e, dt = (encode_texts if a.cmd == "text" else encode_images)(getattr(a, key), a.verbose)
        print(f"{len(e)} {a.cmd}(s) in {dt:.2f}s (wall, incl. context load)", file=sys.stderr)
        s = json.dumps({key: e})
        if a.out:
            with open(a.out, "w") as f:
                f.write(s)
        else:
            print(s[:200] + "...")
    else:
        te, tdt = encode_texts(a.texts, a.verbose)
        ie, idt = encode_images(a.images, a.verbose)
        print(f"text: {tdt:.2f}s  vision: {idt:.2f}s  (wall, incl. context load)", file=sys.stderr)
        w = max(len(os.path.basename(x)) for x in a.images)
        print("cosine similarity (rows=images, cols=texts, * = best)")
        print(" " * w + "  " + "  ".join(f"[{j}]".rjust(8) for j in range(len(a.texts))))
        for i, im in enumerate(a.images):
            row = [cos(ie[i], t) for t in te]
            best = max(range(len(row)), key=row.__getitem__)
            print(os.path.basename(im).ljust(w) + "  " +
                  "  ".join(f"{v:7.4f}" + ("*" if j == best else " ") for j, v in enumerate(row)))
        for j, t in enumerate(a.texts):
            print(f"[{j}] {t}")


if __name__ == "__main__":
    main()
