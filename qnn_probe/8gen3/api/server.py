#!/usr/bin/env python3
"""HTTP endpoint for the UniFi CLIP QNN context binaries on a Snapdragon 8 Gen 3 (HTP v75).

Pure standard library + Pillow (same constraints as unifyclip_8gen3.py).  Inference runs on the
Hexagon NPU through a RESIDENT QNN runtime (unifyclip_resident.py -> native/libunifyclip_qnn.so):
backend, device and both context binaries are loaded once at start-up and stay loaded, so a request
only pays for graphExecute().  (UNIFYCLIP_ENGINE=netrun falls back to spawning qnn-net-run per call.)
The NPU is used by one request at a time (global lock); HTTP parsing / preprocessing of other
requests still runs concurrently.

Run:   ./run_api.sh            (see README / docs/API.md)
Env:   UNIFYCLIP_API_HOST   bind address                         (0.0.0.0)
       UNIFYCLIP_API_PORT   port                                 (8080)
       UNIFYCLIP_API_KEY    if set, require "Authorization: Bearer <key>" or "X-API-Key: <key>"
       UNIFYCLIP_ALLOW_URL  1 = allow {"url": "http(s)://..."} image inputs (default 0, SSRF risk)
       UNIFYCLIP_MAX_BATCH  max items per request                (32)
       UNIFYCLIP_MAX_BODY   max request body in bytes            (33554432)
       UNIFYCLIP_TEXT_CACHE number of cached text embeddings     (4096)
       UNIFYCLIP_ENGINE     resident (default) | netrun (legacy, slow)
       UNIFYCLIP_BURST      1 = NPU performance mode while busy, relaxed when idle (default 1)
       UNIFYCLIP_IDLE_MS    idle time before the NPU is relaxed         (3000)
"""
import base64
import binascii
import io
import json
import math
import os
import struct
import sys
import threading
import time
import urllib.request
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import unifyclip_8gen3 as uc  # noqa: E402
import unifyclip_resident as ur  # noqa: E402

HOST = os.environ.get("UNIFYCLIP_API_HOST", "0.0.0.0")
PORT = int(os.environ.get("UNIFYCLIP_API_PORT", "8080"))
API_KEY = os.environ.get("UNIFYCLIP_API_KEY", "")
ALLOW_URL = os.environ.get("UNIFYCLIP_ALLOW_URL", "0") == "1"
MAX_BATCH = int(os.environ.get("UNIFYCLIP_MAX_BATCH", "32"))
MAX_BODY = int(os.environ.get("UNIFYCLIP_MAX_BODY", str(32 * 1024 * 1024)))
CACHE_N = int(os.environ.get("UNIFYCLIP_TEXT_CACHE", "4096"))
ENGINE_MODE = os.environ.get("UNIFYCLIP_ENGINE", "resident")
BURST = os.environ.get("UNIFYCLIP_BURST", "1") == "1"
IDLE_MS = int(os.environ.get("UNIFYCLIP_IDLE_MS", "3000"))
ENGINE = None  # resident engine, created in main()
LOGIT_SCALE = 100.0  # CLIP's usual exp(logit_scale)

NPU_LOCK = threading.Lock()
START = time.time()
STATS = {"requests": 0, "text_encoded": 0, "text_cache_hits": 0, "images_encoded": 0, "npu_seconds": 0.0}
_tok = None
_cache = OrderedDict()  # text -> raw (un-normalised) embedding
_cache_lock = threading.Lock()


class ApiError(Exception):
    def __init__(self, status, msg, code="bad_request"):
        super().__init__(msg)
        self.status, self.msg, self.code = status, msg, code


# --------------------------------------------------------------------------- helpers
def tokenizer():
    global _tok
    if _tok is None:
        _tok = uc.Tokenizer()
    return _tok


def norm(v):
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def cos(a, b):
    return sum(x * y for x, y in zip(a, b))  # inputs already unit length


def run_npu(model, samples):
    """Serialised NPU call. Returns embeddings (raw)."""
    with NPU_LOCK:
        try:
            if ENGINE is not None:
                embs, dt = ENGINE.run(model, samples)
            else:
                embs, dt = uc.run_graph(model, samples)
        except (SystemExit, ur.EngineError) as e:  # run_graph calls sys.exit() on failure
            raise ApiError(500, "NPU inference failed: %s" % e, "inference_failed")
    STATS["npu_seconds"] += dt
    return embs


def embed_texts(texts):
    """-> list of raw embeddings, uses an LRU cache; only misses go to the NPU."""
    out, miss = [None] * len(texts), []
    with _cache_lock:
        for i, t in enumerate(texts):
            if t in _cache:
                _cache.move_to_end(t)
                out[i] = _cache[t]
                STATS["text_cache_hits"] += 1
            else:
                miss.append(i)
    uniq = list(dict.fromkeys(texts[i] for i in miss))
    if uniq:
        tk, samples = tokenizer(), []
        for t in uniq:
            ids = tk.encode(t)
            eot = ids.index(uc.EOT)
            mask = [1 if k <= eot else 0 for k in range(uc.CTX)]
            ids = ids + [0] * (uc.CTX - len(ids))
            samples.append({"input_ids": struct.pack("<%di" % uc.CTX, *ids),
                            "attention_mask": struct.pack("<%di" % uc.CTX, *mask)})
        embs = run_npu("TextEncoder.bin", samples)
        STATS["text_encoded"] += len(uniq)
        with _cache_lock:
            for t, e in zip(uniq, embs):
                _cache[t] = e
            while len(_cache) > CACHE_N:
                _cache.popitem(last=False)
        by = dict(zip(uniq, embs))
        for i in miss:
            out[i] = by[texts[i]]
    return out


def load_image_bytes(item):
    """item: base64 string / data URI / {"base64": ..} / {"url": ..}  -> bytes"""
    if isinstance(item, dict):
        if "url" in item:
            if not ALLOW_URL:
                raise ApiError(400, "url images are disabled (set UNIFYCLIP_ALLOW_URL=1)")
            try:
                req = urllib.request.Request(item["url"], headers={"User-Agent": "unifyclip-api"})
                with urllib.request.urlopen(req, timeout=15) as r:
                    data = r.read(MAX_BODY + 1)
            except Exception as e:
                raise ApiError(400, "cannot fetch url: %s" % e)
            if len(data) > MAX_BODY:
                raise ApiError(413, "image too large", "too_large")
            return data
        item = item.get("base64") or item.get("data")
    if not isinstance(item, str) or not item:
        raise ApiError(400, "image must be a base64 string, data URI, {\"base64\":..} or {\"url\":..}")
    if item.startswith("data:"):
        item = item.split(",", 1)[-1]
    try:
        return base64.b64decode(item, validate=False)
    except (binascii.Error, ValueError):
        raise ApiError(400, "invalid base64 image")


def prep(data):
    try:
        return uc.prep_image(io.BytesIO(data))
    except Exception as e:
        raise ApiError(400, "cannot decode image: %s" % e, "bad_image")


def embed_images(blobs):
    samples = [{"pixel_values": prep(b)} for b in blobs]
    embs = run_npu("SmartDetect_encoder.bin", samples)
    STATS["images_encoded"] += len(samples)
    return embs


def fmt(vec, normalize, encoding):
    v = norm(vec) if normalize else vec
    if encoding == "base64":
        return base64.b64encode(struct.pack("<%df" % len(v), *v)).decode()
    return v


def as_list(body, key, kind):
    v = body.get(key)
    if isinstance(v, (str, dict)):
        v = [v]
    if not isinstance(v, list) or not v:
        raise ApiError(400, "'%s' must be a non-empty list" % key)
    if len(v) > MAX_BATCH:
        raise ApiError(413, "at most %d %s per request" % (MAX_BATCH, kind), "too_large")
    return v


def as_texts(body, key="texts"):
    v = as_list(body, key, "texts")
    if not all(isinstance(t, str) for t in v):
        raise ApiError(400, "'%s' must contain strings" % key)
    return v


def softmax(xs):
    m = max(xs)
    e = [math.exp(x - m) for x in xs]
    s = sum(e)
    return [x / s for x in e]


# --------------------------------------------------------------------------- endpoints
def ep_text(body, _raw=None):
    texts = as_texts(body)
    enc, nrm = body.get("encoding_format", "float"), body.get("normalize", True)
    t0 = time.time()
    embs = embed_texts(texts)
    return {"model": "unifyclip-text", "dim": uc.DIM,
            "data": [{"index": i, "text": t, "embedding": fmt(e, nrm, enc)} for i, (t, e) in enumerate(zip(texts, embs))],
            "normalized": bool(nrm), "encoding_format": enc, "latency_ms": round((time.time() - t0) * 1000, 1)}


def ep_image(body, raw=None):
    if raw is not None:
        blobs = [raw]
    else:
        blobs = [load_image_bytes(i) for i in as_list(body, "images", "images")]
    enc, nrm = body.get("encoding_format", "float"), body.get("normalize", True)
    t0 = time.time()
    embs = embed_images(blobs)
    return {"model": "unifyclip-vision", "dim": uc.DIM,
            "data": [{"index": i, "embedding": fmt(e, nrm, enc)} for i, e in enumerate(embs)],
            "normalized": bool(nrm), "encoding_format": enc, "latency_ms": round((time.time() - t0) * 1000, 1)}


def ep_match(body, _raw=None):
    texts = as_texts(body)
    blobs = [load_image_bytes(i) for i in as_list(body, "images", "images")]
    t0 = time.time()
    te = [norm(e) for e in embed_texts(texts)]
    ie = [norm(e) for e in embed_images(blobs)]
    sim = [[round(cos(i, t), 6) for t in te] for i in ie]
    res = {"model": "unifyclip", "texts": texts, "similarity": sim,
           "best_text_per_image": [max(range(len(texts)), key=lambda j: r[j]) for r in sim]}
    if body.get("probabilities"):
        res["probabilities"] = [[round(p, 6) for p in softmax([LOGIT_SCALE * s for s in r])] for r in sim]
    res["latency_ms"] = round((time.time() - t0) * 1000, 1)
    return res


def ep_classify(body, _raw=None):
    labels = as_texts(body, "labels")
    tmpl = body.get("template", "a photo of {}")
    if "{}" not in tmpl:
        raise ApiError(400, "'template' must contain {}")
    blobs = [load_image_bytes(i) for i in as_list(body, "images", "images")]
    top_k = max(1, min(int(body.get("top_k", 5)), len(labels)))
    t0 = time.time()
    te = [norm(e) for e in embed_texts([tmpl.replace("{}", l) for l in labels])]
    ie = [norm(e) for e in embed_images(blobs)]
    results = []
    for i in ie:
        sims = [cos(i, t) for t in te]
        probs = softmax([LOGIT_SCALE * s for s in sims])
        order = sorted(range(len(labels)), key=lambda j: -probs[j])[:top_k]
        results.append([{"label": labels[j], "probability": round(probs[j], 6), "similarity": round(sims[j], 6)} for j in order])
    return {"model": "unifyclip", "results": results, "latency_ms": round((time.time() - t0) * 1000, 1)}


def ep_health(_b=None, _r=None):
    ok = all(os.path.isfile(os.path.join(uc.MODELS, f)) for f in ("TextEncoder.bin", "SmartDetect_encoder.bin"))
    eng = "resident" if ENGINE is not None else "netrun"
    return {"status": "ok" if ok else "degraded", "models_present": ok, "engine": eng}


def ep_info(_b=None, _r=None):
    return {"service": "unifyclip-8gen3-api", "backend": "QNN HTP v75 (%s)" % ("resident contexts" if ENGINE is not None else "qnn-net-run per call"),
            "engine": ENGINE.info() if ENGINE is not None else {"mode": "netrun"}, "dim": uc.DIM,
            "text": {"context_length": uc.CTX, "tokenizer": "openai/CLIP BPE"},
            "image": {"input": "224x224 letterbox, NHWC float32", "mean": uc.MEAN, "std": uc.STD},
            "limits": {"max_batch": MAX_BATCH, "max_body_bytes": MAX_BODY},
            "auth_required": bool(API_KEY), "url_images": ALLOW_URL, "uptime_s": round(time.time() - START),
            "stats": dict(STATS, text_cache_size=len(_cache))}


ROUTES = {
    ("GET", "/health"): ep_health, ("GET", "/v1/info"): ep_info,
    ("POST", "/v1/embeddings/text"): ep_text, ("POST", "/v1/embeddings/image"): ep_image,
    ("POST", "/v1/match"): ep_match, ("POST", "/v1/classify"): ep_classify,
}
PUBLIC = {"/health"}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "unifyclip-api"

    def log_message(self, fmt_, *a):
        sys.stderr.write("%s %s\n" % (self.log_date_time_string(), fmt_ % a))

    def _send(self, status, obj):
        data = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, X-API-Key")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _handle(self, method):
        path = self.path.split("?", 1)[0].rstrip("/") or "/"
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY:
                self.close_connection = True
                raise ApiError(413, "body too large", "too_large")
            payload = self.rfile.read(length) if length else b""
            fn = ROUTES.get((method, path))
            if fn is None:
                if any(p == path for _, p in ROUTES):
                    raise ApiError(405, "method not allowed", "method_not_allowed")
                raise ApiError(404, "not found", "not_found")
            if API_KEY and path not in PUBLIC:
                tok = (self.headers.get("Authorization") or "").replace("Bearer ", "", 1) or self.headers.get("X-API-Key", "")
                if tok != API_KEY:
                    raise ApiError(401, "invalid or missing API key", "unauthorized")
            STATS["requests"] += 1
            ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            body, raw = {}, None
            if method == "POST":
                if ctype.startswith("image/") or ctype == "application/octet-stream":
                    raw = payload
                    if path != "/v1/embeddings/image":
                        raise ApiError(400, "raw image bodies are only accepted by /v1/embeddings/image")
                else:
                    try:
                        body = json.loads(payload or b"{}")
                    except ValueError:
                        raise ApiError(400, "invalid JSON body", "invalid_json")
                    if not isinstance(body, dict):
                        raise ApiError(400, "JSON body must be an object")
            self._send(200, fn(body, raw))
        except ApiError as e:
            self._send(e.status, {"error": {"code": e.code, "message": e.msg}})
        except Exception as e:  # noqa
            sys.stderr.write("internal error: %r\n" % (e,))
            self._send(500, {"error": {"code": "internal", "message": str(e)}})

    def do_GET(self):
        self._handle("GET")

    def do_POST(self):
        self._handle("POST")


def main():
    ThreadingHTTPServer.daemon_threads = True
    ThreadingHTTPServer.request_queue_size = 64
    global ENGINE
    if ENGINE_MODE != "netrun":
        t0 = time.time()
        ENGINE = ur.Engine(uc.MODELS, uc.QNN_LIB, uc.QNN_SKEL, burst=BURST, idle_ms=IDLE_MS)
        sys.stderr.write("resident QNN engine ready in %.1fs: %s\n" % (time.time() - t0, json.dumps(ENGINE.info())))
        # warm-up: first graphExecute pays one-off HTP setup costs
        ENGINE.run("TextEncoder.bin", [{"input_ids": struct.pack("<%di" % uc.CTX, *([49406, 320, 1125, 49407] + [0] * (uc.CTX - 4))),
                                        "attention_mask": struct.pack("<%di" % uc.CTX, *([1] * 4 + [0] * (uc.CTX - 4)))}])
        ENGINE.run("SmartDetect_encoder.bin", [{"pixel_values": bytes(224 * 224 * 3 * 4)}])
        uc.FAST_NORM = ENGINE.normalize_rgb
        ENGINE.calls = 0
        ENGINE.exec_ms_total = 0.0
    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    tokenizer()  # warm up
    sys.stderr.write("unifyclip API listening on %s:%d (auth=%s)\n" % (HOST, PORT, "on" if API_KEY else "off"))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
