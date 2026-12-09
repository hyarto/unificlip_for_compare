// libunifyclip_qnn.so -- resident QNN/HTP runtime for the UniFi CLIP context binaries.
//
// Loads the HTP backend, creates the device ONCE, loads each context binary ONCE
// (contextCreateFromBinary + graphRetrieve) and then executes the graphs on demand with
// graphExecute(). This replaces spawning `qnn-net-run` for every request (which re-loaded the
// 600 MB vision context each time). Meant to be driven from Python via ctypes (see
// ../unifyclip_resident.py), but it is a plain C API.
//
// Build (cross, see build_native.sh):  aarch64 g++ -shared -fPIC  -I<QAIRT include/QNN>
//
// Thread-safety: uc_model_run() is serialised per model by an internal mutex.
//
// Optional "burst" power mode: while requests are flowing the HTP is put in PERFORMANCE mode
// (DCVS v3, turbo corners, sleep disabled, RPC polling); after `idle_ms` without requests a
// background thread relaxes it again so an idle service does not keep the NPU clocked up.

#include <dlfcn.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "QnnInterface.h"
#include "QnnTypes.h"
#include "System/QnnSystemContext.h"
#include "System/QnnSystemInterface.h"
#include "HTP/QnnHtpDevice.h"
#include "HTP/QnnHtpPerfInfrastructure.h"

// The (statically linked) libstdc++ references arc4random() (glibc >= 2.36); the device has glibc 2.35.
// Provide a private (hidden) implementation so the library loads on both.
#include <sys/random.h>
extern "C" __attribute__((visibility("hidden"))) uint32_t arc4random(void) {
  uint32_t v = 0;
  if (getrandom(&v, sizeof v, 0) != (ssize_t)sizeof v) v = (uint32_t)rand();
  return v;
}

namespace {

using Clock = std::chrono::steady_clock;

void seterr(char* err, int n, const char* fmt, ...) {
  if (!err || n <= 0) return;
  va_list a;
  va_start(a, fmt);
  vsnprintf(err, (size_t)n, fmt, a);
  va_end(a);
}

void logCb(const char* fmt, QnnLog_Level_t lvl, uint64_t, va_list args) {
  if (lvl <= QNN_LOG_LEVEL_WARN) {
    fprintf(stderr, "[qnn:%d] ", (int)lvl);
    vfprintf(stderr, fmt, args);
    fflush(stderr);
  }
}

struct TView {
  const char* name; Qnn_DataType_t dtype; uint32_t rank; const uint32_t* dims; Qnn_QuantizeParams_t q;
};
TView view(const Qnn_Tensor_t& t) {
  if (t.version == QNN_TENSOR_VERSION_2)
    return {t.v2.name, t.v2.dataType, t.v2.rank, t.v2.dimensions, t.v2.quantizeParams};
  return {t.v1.name, t.v1.dataType, t.v1.rank, t.v1.dimensions, t.v1.quantizeParams};
}
void setRaw(Qnn_Tensor_t& t, void* p, uint32_t bytes) {
  Qnn_ClientBuffer_t cb = {p, bytes};
  if (t.version == QNN_TENSOR_VERSION_2) { t.v2.memType = QNN_TENSORMEMTYPE_RAW; t.v2.clientBuf = cb; }
  else { t.v1.memType = QNN_TENSORMEMTYPE_RAW; t.v1.clientBuf = cb; }
}
size_t dtypeBytes(Qnn_DataType_t d) {
  switch (d) {
    case QNN_DATATYPE_INT_8: case QNN_DATATYPE_UINT_8: case QNN_DATATYPE_SFIXED_POINT_8:
    case QNN_DATATYPE_UFIXED_POINT_8: case QNN_DATATYPE_BOOL_8: return 1;
    case QNN_DATATYPE_INT_16: case QNN_DATATYPE_UINT_16: case QNN_DATATYPE_FLOAT_16:
    case QNN_DATATYPE_BFLOAT_16: case QNN_DATATYPE_SFIXED_POINT_16:
    case QNN_DATATYPE_UFIXED_POINT_16: return 2;
    case QNN_DATATYPE_INT_32: case QNN_DATATYPE_UINT_32: case QNN_DATATYPE_FLOAT_32:
    case QNN_DATATYPE_SFIXED_POINT_32: case QNN_DATATYPE_UFIXED_POINT_32: return 4;
    case QNN_DATATYPE_INT_64: case QNN_DATATYPE_UINT_64: case QNN_DATATYPE_FLOAT_64: return 8;
    default: return 0;
  }
}
size_t numel(const TView& v) {
  size_t n = 1;
  for (uint32_t i = 0; i < v.rank; ++i) n *= v.dims[i];
  return n;
}
float f16_to_f32(uint16_t h) {
  uint32_t s = (h & 0x8000) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff, o;
  if (e == 0) {
    if (m == 0) o = s;
    else { e = 1; while (!(m & 0x400)) { m <<= 1; --e; } m &= 0x3ff; o = s | ((e + 112) << 23) | (m << 13); }
  } else if (e == 31) o = s | 0x7f800000 | (m << 13);
  else o = s | ((e + 112) << 23) | (m << 13);
  float f; memcpy(&f, &o, 4); return f;
}
void scaleOffset(const Qnn_QuantizeParams_t& q, float& scale, int32_t& off) {
  scale = 1.f; off = 0;
  if (q.quantizationEncoding == QNN_QUANTIZATION_ENCODING_SCALE_OFFSET) {
    scale = q.scaleOffsetEncoding.scale; off = q.scaleOffsetEncoding.offset;
  } else if (q.quantizationEncoding == QNN_QUANTIZATION_ENCODING_BW_SCALE_OFFSET) {
    scale = q.bwScaleOffsetEncoding.scale; off = q.bwScaleOffsetEncoding.offset;
  }
}
bool decode(const TView& v, const uint8_t* p, size_t n, float* o) {
  float sc; int32_t off; scaleOffset(v.q, sc, off);
  for (size_t i = 0; i < n; ++i) {
    switch (v.dtype) {
      case QNN_DATATYPE_FLOAT_32: memcpy(&o[i], p + i * 4, 4); break;
      case QNN_DATATYPE_FLOAT_16: { uint16_t h; memcpy(&h, p + i * 2, 2); o[i] = f16_to_f32(h); break; }
      case QNN_DATATYPE_UFIXED_POINT_8: o[i] = sc * ((int)p[i] + off); break;
      case QNN_DATATYPE_UFIXED_POINT_16: { uint16_t u; memcpy(&u, p + i * 2, 2); o[i] = sc * ((int)u + off); break; }
      default: return false;
    }
  }
  return true;
}

}  // namespace

// ---------------------------------------------------------------------------------------------
struct UCRuntime {
  void* backendLib = nullptr;
  void* systemLib = nullptr;
  const QnnInterface_t* qi = nullptr;
  const QnnSystemInterface_t* si = nullptr;
  Qnn_LogHandle_t logger = nullptr;
  Qnn_BackendHandle_t backend = nullptr;
  Qnn_DeviceHandle_t device = nullptr;

  // power management
  QnnHtpDevice_PerfInfrastructure_t perf{};
  bool perfOk = false;
  uint32_t powerId = 0;
  std::mutex perfMu;
  bool boosted = false;
  Clock::time_point lastUse = Clock::now();
  int idleMs = 3000;
  bool burst = false;
  std::thread relaxer;
  std::condition_variable cv;
  bool stop = false;
  std::mutex stopMu;

  void applyPower(bool fast);
  void touch();
};

struct UCModel {
  UCRuntime* rt = nullptr;
  void* map = nullptr;
  size_t mapSize = 0;
  QnnSystemContext_Handle_t sys = nullptr;
  Qnn_ContextHandle_t ctx = nullptr;
  Qnn_GraphHandle_t graph = nullptr;
  std::string graphName;
  std::vector<Qnn_Tensor_t> ins, outs;
  std::vector<std::vector<uint8_t>> outBuf;
  std::mutex mu;
  double loadMs = 0;
};

void UCRuntime::applyPower(bool fast) {
  if (!perfOk) return;
  QnnHtpPerfInfrastructure_PowerConfig_t dcvs = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_INIT;
  dcvs.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3;
  auto& d = dcvs.dcvsV3Config;
  d.contextId = powerId;
  d.setDcvsEnable = 1;
  d.setSleepLatency = 1;
  d.setSleepDisable = 1;
  d.setBusParams = 1;
  d.setCoreParams = 1;
  if (fast) {
    d.dcvsEnable = 0;
    d.powerMode = QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE;
    d.sleepLatency = 40;
    d.sleepDisable = 1;
    d.busVoltageCornerMin = d.busVoltageCornerTarget = d.busVoltageCornerMax = DCVS_VOLTAGE_VCORNER_TURBO;
    d.coreVoltageCornerMin = d.coreVoltageCornerTarget = d.coreVoltageCornerMax = DCVS_VOLTAGE_VCORNER_TURBO;
  } else {
    d.dcvsEnable = 1;
    d.powerMode = QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_ADJUST_UP_DOWN;
    d.sleepLatency = 1000;
    d.sleepDisable = 0;
    d.busVoltageCornerMin = DCVS_VOLTAGE_VCORNER_MIN_VOLTAGE_CORNER;
    d.busVoltageCornerTarget = DCVS_VOLTAGE_VCORNER_SVS;
    d.busVoltageCornerMax = DCVS_VOLTAGE_VCORNER_TURBO;
    d.coreVoltageCornerMin = DCVS_VOLTAGE_VCORNER_MIN_VOLTAGE_CORNER;
    d.coreVoltageCornerTarget = DCVS_VOLTAGE_VCORNER_SVS;
    d.coreVoltageCornerMax = DCVS_VOLTAGE_VCORNER_TURBO;
  }
  QnnHtpPerfInfrastructure_PowerConfig_t poll = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_INIT;
  poll.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_POLLING_TIME;
  poll.rpcPollingTimeConfig = fast ? 9999 : 0;
  QnnHtpPerfInfrastructure_PowerConfig_t lat = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_INIT;
  lat.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_CONTROL_LATENCY;
  lat.rpcControlLatencyConfig = fast ? 100 : 0;
  const QnnHtpPerfInfrastructure_PowerConfig_t* cfg[] = {&dcvs, &poll, &lat, nullptr};
  Qnn_ErrorHandle_t e = perf.setPowerConfig(powerId, cfg);
  if (e != QNN_SUCCESS) fprintf(stderr, "[unifyclip] setPowerConfig(%s) -> 0x%lx\n", fast ? "burst" : "relax", (unsigned long)e);
}

void UCRuntime::touch() {
  if (!burst || !perfOk) return;
  std::lock_guard<std::mutex> g(perfMu);
  lastUse = Clock::now();
  if (!boosted) { applyPower(true); boosted = true; }
}

extern "C" {

UCRuntime* uc_runtime_create(const char* backendPath, const char* systemPath, int burst, int idle_ms,
                             char* err, int errlen) {
  auto* rt = new UCRuntime();
  rt->burst = burst != 0;
  if (idle_ms > 0) rt->idleMs = idle_ms;
  rt->backendLib = dlopen(backendPath, RTLD_NOW | RTLD_LOCAL);
  if (!rt->backendLib) { seterr(err, errlen, "dlopen(%s): %s", backendPath, dlerror()); delete rt; return nullptr; }
  rt->systemLib = dlopen(systemPath, RTLD_NOW | RTLD_LOCAL);
  if (!rt->systemLib) { seterr(err, errlen, "dlopen(%s): %s", systemPath, dlerror()); delete rt; return nullptr; }

  using GetProv = Qnn_ErrorHandle_t (*)(const QnnInterface_t***, uint32_t*);
  auto gp = (GetProv)dlsym(rt->backendLib, "QnnInterface_getProviders");
  const QnnInterface_t** provs = nullptr; uint32_t np = 0;
  if (!gp || gp(&provs, &np) != QNN_SUCCESS || !np) { seterr(err, errlen, "QnnInterface_getProviders failed"); delete rt; return nullptr; }
  for (uint32_t i = 0; i < np; ++i)
    if (provs[i]->apiVersion.coreApiVersion.major == QNN_API_VERSION_MAJOR) { rt->qi = provs[i]; break; }
  if (!rt->qi) { seterr(err, errlen, "no QNN provider with core API major %d", QNN_API_VERSION_MAJOR); delete rt; return nullptr; }

  using GetSys = Qnn_ErrorHandle_t (*)(const QnnSystemInterface_t***, uint32_t*);
  auto gs = (GetSys)dlsym(rt->systemLib, "QnnSystemInterface_getProviders");
  const QnnSystemInterface_t** sp = nullptr; uint32_t ns = 0;
  if (!gs || gs(&sp, &ns) != QNN_SUCCESS || !ns) { seterr(err, errlen, "QnnSystemInterface_getProviders failed"); delete rt; return nullptr; }
  for (uint32_t i = 0; i < ns; ++i)
    if (sp[i]->systemApiVersion.major == QNN_SYSTEM_API_VERSION_MAJOR) { rt->si = sp[i]; break; }
  if (!rt->si) { seterr(err, errlen, "no compatible QNN system provider"); delete rt; return nullptr; }

  auto& f = rt->qi->QNN_INTERFACE_VER_NAME;
  if (f.logCreate) f.logCreate(logCb, QNN_LOG_LEVEL_WARN, &rt->logger);
  Qnn_ErrorHandle_t e = f.backendCreate(rt->logger, nullptr, &rt->backend);
  if (e != QNN_SUCCESS) { seterr(err, errlen, "backendCreate failed 0x%lx", (unsigned long)e); delete rt; return nullptr; }
  if (f.deviceCreate) {
    e = f.deviceCreate(rt->logger, nullptr, &rt->device);
    if (e != QNN_SUCCESS) { seterr(err, errlen, "deviceCreate failed 0x%lx (no usable HTP device?)", (unsigned long)e); delete rt; return nullptr; }
  }

  if (f.deviceGetInfrastructure && rt->device) {
    QnnDevice_Infrastructure_t infra = nullptr;
    if (f.deviceGetInfrastructure(&infra) == QNN_SUCCESS && infra) {
      auto* hi = (QnnHtpDevice_Infrastructure_t*)infra;
      if (hi->infraType == QNN_HTP_DEVICE_INFRASTRUCTURE_TYPE_PERF && hi->perfInfra.createPowerConfigId &&
          hi->perfInfra.setPowerConfig) {
        rt->perf = hi->perfInfra;
        if (rt->perf.createPowerConfigId(0, 0, &rt->powerId) == QNN_SUCCESS) rt->perfOk = true;
      }
    }
  }
  if (rt->burst && rt->perfOk) {
    rt->relaxer = std::thread([rt]() {
      std::unique_lock<std::mutex> lk(rt->stopMu);
      while (!rt->stop) {
        rt->cv.wait_for(lk, std::chrono::milliseconds(500));
        if (rt->stop) break;
        std::lock_guard<std::mutex> g(rt->perfMu);
        if (rt->boosted &&
            std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - rt->lastUse).count() > rt->idleMs) {
          rt->applyPower(false);
          rt->boosted = false;
        }
      }
    });
  }
  return rt;
}

int uc_runtime_perf_ok(UCRuntime* rt) { return rt && rt->perfOk ? 1 : 0; }

UCModel* uc_model_load(UCRuntime* rt, const char* path, char* err, int errlen) {
  auto m = new UCModel();
  m->rt = rt;
  int fd = open(path, O_RDONLY);
  struct stat st;
  if (fd < 0 || fstat(fd, &st) != 0) { seterr(err, errlen, "open(%s) failed", path); if (fd >= 0) close(fd); delete m; return nullptr; }
  m->mapSize = (size_t)st.st_size;
  m->map = mmap(nullptr, m->mapSize, PROT_READ, MAP_PRIVATE, fd, 0);
  close(fd);
  if (m->map == MAP_FAILED) { seterr(err, errlen, "mmap(%s) failed", path); m->map = nullptr; delete m; return nullptr; }

  if (rt->si->QNN_SYSTEM_INTERFACE_VER_NAME.systemContextCreate(&m->sys) != QNN_SUCCESS) {
    seterr(err, errlen, "systemContextCreate failed"); delete m; return nullptr;
  }
  const QnnSystemContext_BinaryInfo_t* bi = nullptr; Qnn_ContextBinarySize_t sz = 0;
  Qnn_ErrorHandle_t e = rt->si->QNN_SYSTEM_INTERFACE_VER_NAME.systemContextGetBinaryInfo(m->sys, m->map, m->mapSize, &bi, &sz);
  if (e != QNN_SUCCESS || !bi) { seterr(err, errlen, "systemContextGetBinaryInfo failed 0x%lx", (unsigned long)e); delete m; return nullptr; }
  uint32_t ng = 0; QnnSystemContext_GraphInfo_t* g = nullptr;
  if (bi->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1) { ng = bi->contextBinaryInfoV1.numGraphs; g = bi->contextBinaryInfoV1.graphs; }
  else if (bi->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2) { ng = bi->contextBinaryInfoV2.numGraphs; g = bi->contextBinaryInfoV2.graphs; }
  else { ng = bi->contextBinaryInfoV3.numGraphs; g = bi->contextBinaryInfoV3.graphs; }
  if (!ng) { seterr(err, errlen, "context binary has no graphs"); delete m; return nullptr; }
  const char* name = nullptr; uint32_t ni = 0, no = 0; Qnn_Tensor_t *ins = nullptr, *outs = nullptr;
  if (g[0].version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1) {
    auto& x = g[0].graphInfoV1; name = x.graphName; ni = x.numGraphInputs; ins = x.graphInputs; no = x.numGraphOutputs; outs = x.graphOutputs;
  } else if (g[0].version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_2) {
    auto& x = g[0].graphInfoV2; name = x.graphName; ni = x.numGraphInputs; ins = x.graphInputs; no = x.numGraphOutputs; outs = x.graphOutputs;
  } else {
    auto& x = g[0].graphInfoV3; name = x.graphName; ni = x.numGraphInputs; ins = x.graphInputs; no = x.numGraphOutputs; outs = x.graphOutputs;
  }
  m->graphName = name ? name : "";
  m->ins.assign(ins, ins + ni);
  m->outs.assign(outs, outs + no);

  auto& f = rt->qi->QNN_INTERFACE_VER_NAME;
  auto t0 = Clock::now();
  e = f.contextCreateFromBinary(rt->backend, rt->device, nullptr, m->map, m->mapSize, &m->ctx, nullptr);
  m->loadMs = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  if (e != QNN_SUCCESS) { seterr(err, errlen, "contextCreateFromBinary failed 0x%lx", (unsigned long)e); delete m; return nullptr; }
  e = f.graphRetrieve(m->ctx, m->graphName.c_str(), &m->graph);
  if (e != QNN_SUCCESS) { seterr(err, errlen, "graphRetrieve(%s) failed 0x%lx", m->graphName.c_str(), (unsigned long)e); delete m; return nullptr; }

  m->outBuf.resize(m->outs.size());
  for (size_t i = 0; i < m->outs.size(); ++i) {
    TView v = view(m->outs[i]);
    m->outBuf[i].assign(numel(v) * dtypeBytes(v.dtype), 0);
    setRaw(m->outs[i], m->outBuf[i].data(), (uint32_t)m->outBuf[i].size());
  }
  return m;
}

// (x - mean[c]) / std[c] for interleaved RGB bytes -> interleaved float32 (same maths as the python LUT).
void uc_normalize_rgb(const uint8_t* rgb, size_t npix, const double* mean, const double* stdv, float* out) {
  double lut[3][256];
  for (int c = 0; c < 3; ++c)
    for (int v = 0; v < 256; ++v) lut[c][v] = (v - mean[c]) / stdv[c];
  for (size_t i = 0; i < npix; ++i) {
    out[3 * i] = (float)lut[0][rgb[3 * i]];
    out[3 * i + 1] = (float)lut[1][rgb[3 * i + 1]];
    out[3 * i + 2] = (float)lut[2][rgb[3 * i + 2]];
  }
}

double uc_model_load_ms(UCModel* m) { return m ? m->loadMs : 0; }
int uc_model_num_inputs(UCModel* m) { return (int)m->ins.size(); }
const char* uc_model_input_name(UCModel* m, int i) { return view(m->ins[i]).name; }
size_t uc_model_input_bytes(UCModel* m, int i) { TView v = view(m->ins[i]); return numel(v) * dtypeBytes(v.dtype); }
int uc_model_input_dtype(UCModel* m, int i) { return (int)view(m->ins[i]).dtype; }
size_t uc_model_output_floats(UCModel* m) { return m->outs.empty() ? 0 : numel(view(m->outs[0])); }

// inputs[i] = raw bytes for graph input i (graph order, native dtype). Output 0 is decoded to fp32.
int uc_model_run(UCModel* m, const void* const* inputs, const size_t* sizes, int n, float* out,
                 size_t out_floats, double* exec_ms, char* err, int errlen) {
  if ((size_t)n != m->ins.size()) { seterr(err, errlen, "expected %zu inputs, got %d", m->ins.size(), n); return 1; }
  std::lock_guard<std::mutex> lk(m->mu);
  for (int i = 0; i < n; ++i) {
    TView v = view(m->ins[i]);
    size_t want = numel(v) * dtypeBytes(v.dtype);
    if (sizes[i] != want) { seterr(err, errlen, "input %d (%s): expected %zu bytes, got %zu", i, v.name, want, sizes[i]); return 1; }
    setRaw(m->ins[i], const_cast<void*>(inputs[i]), (uint32_t)want);
  }
  TView ov = view(m->outs[0]);
  if (numel(ov) > out_floats) { seterr(err, errlen, "output buffer too small"); return 1; }
  m->rt->touch();
  auto& f = m->rt->qi->QNN_INTERFACE_VER_NAME;
  auto t0 = Clock::now();
  Qnn_ErrorHandle_t e = f.graphExecute(m->graph, m->ins.data(), (uint32_t)m->ins.size(), m->outs.data(),
                                       (uint32_t)m->outs.size(), nullptr, nullptr);
  double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  if (exec_ms) *exec_ms = ms;
  m->rt->touch();
  if (e != QNN_SUCCESS) { seterr(err, errlen, "graphExecute failed 0x%lx", (unsigned long)e); return 2; }
  if (!decode(ov, m->outBuf[0].data(), numel(ov), out)) { seterr(err, errlen, "unsupported output dtype"); return 3; }
  return 0;
}

void uc_model_free(UCModel* m) {
  if (!m) return;
  auto& f = m->rt->qi->QNN_INTERFACE_VER_NAME;
  if (m->ctx) f.contextFree(m->ctx, nullptr);
  if (m->sys) m->rt->si->QNN_SYSTEM_INTERFACE_VER_NAME.systemContextFree(m->sys);
  if (m->map) munmap(m->map, m->mapSize);
  delete m;
}

void uc_runtime_destroy(UCRuntime* rt) {
  if (!rt) return;
  if (rt->relaxer.joinable()) {
    { std::lock_guard<std::mutex> g(rt->stopMu); rt->stop = true; }
    rt->cv.notify_all();
    rt->relaxer.join();
  }
  auto& f = rt->qi->QNN_INTERFACE_VER_NAME;
  if (rt->perfOk) {
    rt->applyPower(false);
    if (rt->perf.destroyPowerConfigId) rt->perf.destroyPowerConfigId(rt->powerId);
  }
  if (rt->device && f.deviceFree) f.deviceFree(rt->device);
  if (rt->backend && f.backendFree) f.backendFree(rt->backend);
  if (rt->logger && f.logFree) f.logFree(rt->logger);
  delete rt;
}

}  // extern "C"
