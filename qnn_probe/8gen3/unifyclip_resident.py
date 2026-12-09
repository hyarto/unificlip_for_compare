#!/usr/bin/env python3
"""Resident QNN engine: keeps the HTP backend + both UniFi CLIP contexts loaded in this process.

Thin ctypes wrapper around native/libunifyclip_qnn.so (see native/unifyclip_qnn.cpp).
Replaces unifyclip_8gen3.run_graph() (which spawns qnn-net-run, i.e. re-loads the context, for
every call).  Same call shape:  ``Engine.run("TextEncoder.bin", [ {input_name: bytes}, ... ])
-> (list_of_768_float_lists, seconds)``.

IMPORTANT: ADSP_LIBRARY_PATH / LD_LIBRARY_PATH must be set *before* the process starts (the
HTP stub is dlopen()ed by the backend); api/run_api.sh does that.
"""
import ctypes
import os
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DIM = 768
_ERR = 512


class EngineError(RuntimeError):
    pass


class Engine:
    def __init__(self, models_dir, qnn_lib_dir, qnn_skel_dir, lib_path=None, burst=True, idle_ms=3000,
                 model_files=("TextEncoder.bin", "SmartDetect_encoder.bin")):
        lib_path = lib_path or os.environ.get("UNIFYCLIP_NATIVE_LIB") or os.path.join(HERE, "native", "libunifyclip_qnn.so")
        if not os.path.isfile(lib_path):
            raise EngineError("native library not found: %s (build it with native/build_native.sh)" % lib_path)
        # Make sure the DSP skel is findable (must precede backend creation; harmless if already set).
        os.environ.setdefault("ADSP_LIBRARY_PATH", "%s;/usr/lib/rfsa/adsp;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp" % qnn_skel_dir)
        L = self.lib = ctypes.CDLL(lib_path)
        c_void_p, c_char_p, c_int, c_size_t = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_size_t
        L.uc_runtime_create.restype = c_void_p
        L.uc_runtime_create.argtypes = [c_char_p, c_char_p, c_int, c_int, c_char_p, c_int]
        L.uc_runtime_perf_ok.argtypes = [c_void_p]
        L.uc_model_load.restype = c_void_p
        L.uc_model_load.argtypes = [c_void_p, c_char_p, c_char_p, c_int]
        L.uc_model_load_ms.restype = ctypes.c_double
        L.uc_model_load_ms.argtypes = [c_void_p]
        L.uc_model_num_inputs.argtypes = [c_void_p]
        L.uc_model_input_name.restype = c_char_p
        L.uc_model_input_name.argtypes = [c_void_p, c_int]
        L.uc_model_input_bytes.restype = c_size_t
        L.uc_model_input_bytes.argtypes = [c_void_p, c_int]
        L.uc_model_output_floats.restype = c_size_t
        L.uc_model_output_floats.argtypes = [c_void_p]
        L.uc_model_run.argtypes = [c_void_p, ctypes.POINTER(c_void_p), ctypes.POINTER(c_size_t), c_int,
                                   ctypes.POINTER(ctypes.c_float), c_size_t, ctypes.POINTER(ctypes.c_double),
                                   c_char_p, c_int]
        L.uc_normalize_rgb.argtypes = [c_char_p, c_size_t, ctypes.POINTER(ctypes.c_double),
                                       ctypes.POINTER(ctypes.c_double), ctypes.c_void_p]
        L.uc_model_free.argtypes = [c_void_p]
        L.uc_runtime_destroy.argtypes = [c_void_p]

        err = ctypes.create_string_buffer(_ERR)
        t0 = time.time()
        self.rt = L.uc_runtime_create(os.path.join(qnn_lib_dir, "libQnnHtp.so").encode(),
                                      os.path.join(qnn_lib_dir, "libQnnSystem.so").encode(),
                                      1 if burst else 0, idle_ms, err, _ERR)
        if not self.rt:
            raise EngineError("runtime create failed: %s" % err.value.decode(errors="replace"))
        self.init_s = time.time() - t0
        self.perf_ok = bool(L.uc_runtime_perf_ok(self.rt))
        self.burst = bool(burst) and self.perf_ok
        self.models = {}   # file -> dict(h, names, nbytes, out_floats, load_ms)
        for f in model_files:
            err = ctypes.create_string_buffer(_ERR)
            h = L.uc_model_load(self.rt, os.path.join(models_dir, f).encode(), err, _ERR)
            if not h:
                raise EngineError("load %s failed: %s" % (f, err.value.decode(errors="replace")))
            n = L.uc_model_num_inputs(h)
            self.models[f] = {
                "h": h,
                "names": [L.uc_model_input_name(h, i).decode() for i in range(n)],
                "nbytes": [L.uc_model_input_bytes(h, i) for i in range(n)],
                "out": L.uc_model_output_floats(h),
                "load_ms": L.uc_model_load_ms(h),
            }
        self.calls = 0
        self.exec_ms_total = 0.0

    def normalize_rgb(self, raw, mean, std):
        """interleaved RGB bytes -> float32 NHWC bytes ((x-mean)/std), done natively (~1 ms)."""
        npix = len(raw) // 3
        out = ctypes.create_string_buffer(npix * 12)
        self.lib.uc_normalize_rgb(raw, npix, (ctypes.c_double * 3)(*mean), (ctypes.c_double * 3)(*std), out)
        return out.raw

    def info(self):
        return {"init_s": round(self.init_s, 3), "burst_power_mode": self.burst,
                "models": {k: {"inputs": dict(zip(v["names"], v["nbytes"])), "output_floats": v["out"],
                               "context_load_ms": round(v["load_ms"], 1)} for k, v in self.models.items()},
                "calls": self.calls,
                "avg_exec_ms": round(self.exec_ms_total / self.calls, 2) if self.calls else None}

    def run(self, model, samples):
        """samples: list of dict(input_name -> raw bytes in the tensor's native dtype)."""
        m = self.models[model]
        n = len(m["names"])
        out = (ctypes.c_float * m["out"])()
        res = []
        t0 = time.time()
        for s in samples:
            bufs = [s[name] for name in m["names"]]
            keep = [ctypes.c_char_p(b) for b in bufs]  # keeps the bytes objects alive & pinned
            ptrs = (ctypes.c_void_p * n)(*[ctypes.cast(k, ctypes.c_void_p) for k in keep])
            sizes = (ctypes.c_size_t * n)(*[len(b) for b in bufs])
            ms = ctypes.c_double(0)
            err = ctypes.create_string_buffer(_ERR)
            rc = self.lib.uc_model_run(m["h"], ptrs, sizes, n, out, m["out"], ctypes.byref(ms), err, _ERR)
            if rc != 0:
                raise EngineError("inference failed: %s" % err.value.decode(errors="replace"))
            self.calls += 1
            self.exec_ms_total += ms.value
            res.append(list(out))
        return res, time.time() - t0

    def close(self):
        for m in self.models.values():
            self.lib.uc_model_free(m["h"])
        self.models = {}
        self.lib.uc_runtime_destroy(self.rt)
        self.rt = None
