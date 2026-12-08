// qnn_clip_probe — inspect / load / run QNN context binaries (UNVR-AI8 CLIP encoders)
//
//   info : parse the context binary with libQnnSystem.so (no hardware needed)
//   run  : load the context binary with a QNN backend (libQnnHtp.so), retrieve
//          the graph, feed synthetic input, execute and print output statistics
//
// Build against the Qualcomm AI Runtime (QAIRT) SDK headers (NOT redistributed here):
//   see build_host.sh / build_android.sh
//
// Usage:
//   qnn_clip_probe info <model.bin> [--system libQnnSystem.so]
//   qnn_clip_probe run  <model.bin> --kind {vision|text}
//                       [--backend libQnnHtp.so] [--system libQnnSystem.so]
//                       [--iters N] [--dump out.f32]
//                       [--ids-file ids.txt]   (text: one comma-separated token-id row per prompt)
//                       [--image img.f32]      (vision: raw float32 NHWC, already normalised)
//
// Exit codes: 0 ok, 2 usage, 3 system lib/info failure, 4 backend/device failure,
//             5 context creation failure, 6 graph retrieve/exec failure

#include <dlfcn.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "QnnInterface.h"
#include "QnnTypes.h"
#include "System/QnnSystemContext.h"
#include "System/QnnSystemInterface.h"
#include "HTP/QnnHtpDevice.h"
#include "HTP/QnnHtpSystemContext.h"

// ----------------------------------------------------------------------------
// helpers
// ----------------------------------------------------------------------------
struct Mapped {
  void* data = nullptr;
  size_t size = 0;
};

static bool mapFile(const char* path, Mapped& m) {
  int fd = open(path, O_RDONLY);
  if (fd < 0) { perror("open"); return false; }
  struct stat st;
  if (fstat(fd, &st) != 0) { perror("fstat"); close(fd); return false; }
  m.size = (size_t)st.st_size;
  m.data = mmap(nullptr, m.size, PROT_READ, MAP_PRIVATE, fd, 0);
  close(fd);
  if (m.data == MAP_FAILED) { perror("mmap"); m.data = nullptr; return false; }
  return true;
}

// Version-agnostic tensor accessors (V1/V2 share the leading fields)
struct TView {
  const char* name; Qnn_TensorType_t type; Qnn_DataType_t dtype;
  uint32_t rank; const uint32_t* dims; Qnn_QuantizeParams_t q;
};
static TView view(const Qnn_Tensor_t& t) {
  if (t.version == QNN_TENSOR_VERSION_2)
    return {t.v2.name, t.v2.type, t.v2.dataType, t.v2.rank, t.v2.dimensions, t.v2.quantizeParams};
  return {t.v1.name, t.v1.type, t.v1.dataType, t.v1.rank, t.v1.dimensions, t.v1.quantizeParams};
}

static size_t dtypeBytes(Qnn_DataType_t d) {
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
static const char* dtypeName(Qnn_DataType_t d) {
  switch (d) {
    case QNN_DATATYPE_INT_8: return "INT_8"; case QNN_DATATYPE_INT_16: return "INT_16";
    case QNN_DATATYPE_INT_32: return "INT_32"; case QNN_DATATYPE_INT_64: return "INT_64";
    case QNN_DATATYPE_UINT_8: return "UINT_8"; case QNN_DATATYPE_UINT_16: return "UINT_16";
    case QNN_DATATYPE_UINT_32: return "UINT_32"; case QNN_DATATYPE_FLOAT_16: return "FLOAT_16";
    case QNN_DATATYPE_BFLOAT_16: return "BFLOAT_16"; case QNN_DATATYPE_FLOAT_32: return "FLOAT_32";
    case QNN_DATATYPE_SFIXED_POINT_8: return "SFIXED_POINT_8";
    case QNN_DATATYPE_SFIXED_POINT_16: return "SFIXED_POINT_16";
    case QNN_DATATYPE_UFIXED_POINT_8: return "UFIXED_POINT_8";
    case QNN_DATATYPE_UFIXED_POINT_16: return "UFIXED_POINT_16";
    default: return "OTHER";
  }
}
static size_t numel(const TView& v) {
  size_t n = 1;
  for (uint32_t i = 0; i < v.rank; ++i) n *= v.dims[i];
  return n;
}

static uint16_t f32_to_f16(float f) {
  uint32_t x; memcpy(&x, &f, 4);
  uint32_t sign = (x >> 16) & 0x8000, e = (x >> 23) & 0xff, m = x & 0x7fffff;
  if (e == 0xff) return sign | 0x7c00 | (m ? 0x200 : 0);
  int ne = (int)e - 127 + 15;
  if (ne >= 31) return sign | 0x7c00;
  if (ne <= 0) {
    if (ne < -10) return sign;
    m |= 0x800000;
    return sign | (uint16_t)((m >> (14 - ne)) + ((m >> (13 - ne)) & 1));
  }
  return sign | (ne << 10) | (m >> 13);
}
static float f16_to_f32(uint16_t h) {
  uint32_t s = (h & 0x8000) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff, o;
  if (e == 0) {
    if (m == 0) o = s;
    else { e = 1; while (!(m & 0x400)) { m <<= 1; --e; } m &= 0x3ff; o = s | ((e + 112) << 23) | (m << 13); }
  } else if (e == 31) o = s | 0x7f800000 | (m << 13);
  else o = s | ((e + 112) << 23) | (m << 13);
  float f; memcpy(&f, &o, 4); return f;
}

static void scaleOffset(const Qnn_QuantizeParams_t& q, float& scale, int32_t& off) {
  scale = 1.f; off = 0;
  if (q.quantizationEncoding == QNN_QUANTIZATION_ENCODING_SCALE_OFFSET) {
    scale = q.scaleOffsetEncoding.scale; off = q.scaleOffsetEncoding.offset;
  } else if (q.quantizationEncoding == QNN_QUANTIZATION_ENCODING_BW_SCALE_OFFSET) {
    scale = q.bwScaleOffsetEncoding.scale; off = q.bwScaleOffsetEncoding.offset;
  }
}

// float -> raw bytes in the tensor's dtype
static std::vector<uint8_t> encode(const TView& v, const std::vector<float>& x) {
  size_t n = x.size(), b = dtypeBytes(v.dtype);
  std::vector<uint8_t> out(n * b);
  float sc; int32_t off; scaleOffset(v.q, sc, off);
  for (size_t i = 0; i < n; ++i) {
    switch (v.dtype) {
      case QNN_DATATYPE_FLOAT_32: memcpy(&out[i * 4], &x[i], 4); break;
      case QNN_DATATYPE_FLOAT_16: { uint16_t h = f32_to_f16(x[i]); memcpy(&out[i * 2], &h, 2); break; }
      case QNN_DATATYPE_INT_32: { int32_t k = (int32_t)x[i]; memcpy(&out[i * 4], &k, 4); break; }
      case QNN_DATATYPE_UINT_32: { uint32_t k = (uint32_t)x[i]; memcpy(&out[i * 4], &k, 4); break; }
      case QNN_DATATYPE_UFIXED_POINT_8: { long k = lroundf(x[i] / sc) - off; out[i] = (uint8_t)std::min(255L, std::max(0L, k)); break; }
      case QNN_DATATYPE_UFIXED_POINT_16: { long k = lroundf(x[i] / sc) - off; uint16_t u = (uint16_t)std::min(65535L, std::max(0L, k)); memcpy(&out[i * 2], &u, 2); break; }
      default: fprintf(stderr, "encode: unsupported dtype %s\n", dtypeName(v.dtype)); break;
    }
  }
  return out;
}
static std::vector<float> decode(const TView& v, const uint8_t* p, size_t n) {
  std::vector<float> o(n);
  float sc; int32_t off; scaleOffset(v.q, sc, off);
  for (size_t i = 0; i < n; ++i) {
    switch (v.dtype) {
      case QNN_DATATYPE_FLOAT_32: memcpy(&o[i], p + i * 4, 4); break;
      case QNN_DATATYPE_FLOAT_16: { uint16_t h; memcpy(&h, p + i * 2, 2); o[i] = f16_to_f32(h); break; }
      case QNN_DATATYPE_UFIXED_POINT_8: o[i] = sc * ((int)p[i] + off); break;
      case QNN_DATATYPE_UFIXED_POINT_16: { uint16_t u; memcpy(&u, p + i * 2, 2); o[i] = sc * ((int)u + off); break; }
      default: o[i] = NAN;
    }
  }
  return o;
}

static void printTensor(const char* tag, const Qnn_Tensor_t& t) {
  TView v = view(t);
  float sc; int32_t off; scaleOffset(v.q, sc, off);
  printf("    %s name=%s dtype=%s dims=[", tag, v.name ? v.name : "?", dtypeName(v.dtype));
  for (uint32_t i = 0; i < v.rank; ++i) printf("%s%u", i ? "," : "", v.dims[i]);
  printf("] quant_enc=%d scale=%g offset=%d\n", (int)v.q.quantizationEncoding, sc, off);
}

// ----------------------------------------------------------------------------
// system interface
// ----------------------------------------------------------------------------
struct SysCtx {
  void* lib = nullptr;
  const QnnSystemInterface_t* iface = nullptr;
  QnnSystemContext_Handle_t h = nullptr;
};

static bool openSystem(const char* path, SysCtx& s) {
  s.lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
  if (!s.lib) { fprintf(stderr, "[system] dlopen(%s) failed: %s\n", path, dlerror()); return false; }
  using GetProv = Qnn_ErrorHandle_t (*)(const QnnSystemInterface_t***, uint32_t*);
  auto gp = (GetProv)dlsym(s.lib, "QnnSystemInterface_getProviders");
  if (!gp) { fprintf(stderr, "[system] no QnnSystemInterface_getProviders\n"); return false; }
  const QnnSystemInterface_t** provs = nullptr; uint32_t n = 0;
  if (gp(&provs, &n) != QNN_SUCCESS || !n) { fprintf(stderr, "[system] getProviders failed\n"); return false; }
  for (uint32_t i = 0; i < n; ++i) {
    if (provs[i]->systemApiVersion.major == QNN_SYSTEM_API_VERSION_MAJOR) { s.iface = provs[i]; break; }
  }
  if (!s.iface) { fprintf(stderr, "[system] no compatible provider (want major %d)\n", QNN_SYSTEM_API_VERSION_MAJOR); return false; }
  printf("[system] %s  systemApi %u.%u.%u\n", path, s.iface->systemApiVersion.major,
         s.iface->systemApiVersion.minor, s.iface->systemApiVersion.patch);
  if (s.iface->QNN_SYSTEM_INTERFACE_VER_NAME.systemContextCreate(&s.h) != QNN_SUCCESS) {
    fprintf(stderr, "[system] systemContextCreate failed\n"); return false;
  }
  return true;
}

struct IoInfo {
  std::string graphName;
  std::vector<Qnn_Tensor_t> in, out;
};

static void printGraphs(uint32_t n, QnnSystemContext_GraphInfo_t* g, std::vector<IoInfo>* io) {
  for (uint32_t i = 0; i < n; ++i) {
    const char* name = nullptr; uint32_t ni = 0, no = 0; Qnn_Tensor_t *ins = nullptr, *outs = nullptr;
    if (g[i].version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1) {
      auto& x = g[i].graphInfoV1; name = x.graphName; ni = x.numGraphInputs; ins = x.graphInputs; no = x.numGraphOutputs; outs = x.graphOutputs;
    } else if (g[i].version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_2) {
      auto& x = g[i].graphInfoV2; name = x.graphName; ni = x.numGraphInputs; ins = x.graphInputs; no = x.numGraphOutputs; outs = x.graphOutputs;
    } else {
      auto& x = g[i].graphInfoV3; name = x.graphName; ni = x.numGraphInputs; ins = x.graphInputs; no = x.numGraphOutputs; outs = x.graphOutputs;
    }
    printf("  graph[%u] name=%s (graphInfo v%d) inputs=%u outputs=%u\n", i, name, (int)g[i].version, ni, no);
    for (uint32_t k = 0; k < ni; ++k) printTensor("in ", ins[k]);
    for (uint32_t k = 0; k < no; ++k) printTensor("out", outs[k]);
    if (io) {
      IoInfo e; e.graphName = name;
      e.in.assign(ins, ins + ni); e.out.assign(outs, outs + no);
      io->push_back(e);
    }
  }
}

static bool dumpInfo(SysCtx& s, const Mapped& m, std::vector<IoInfo>* io) {
  const QnnSystemContext_BinaryInfo_t* bi = nullptr; Qnn_ContextBinarySize_t sz = 0;
  Qnn_ErrorHandle_t e = s.iface->QNN_SYSTEM_INTERFACE_VER_NAME.systemContextGetBinaryInfo(
      s.h, m.data, m.size, &bi, &sz);
  if (e != QNN_SUCCESS || !bi) {
    fprintf(stderr, "[system] systemContextGetBinaryInfo FAILED, error=0x%lx (%lu)\n", (unsigned long)e, (unsigned long)e);
    return false;
  }
  printf("[binary] BinaryInfo version=%d\n", (int)bi->version);
  auto ver = [](const char* k, Qnn_Version_t v) { printf("  %s = %u.%u.%u\n", k, v.major, v.minor, v.patch); };
  uint32_t ng = 0; QnnSystemContext_GraphInfo_t* gr = nullptr;
  auto common = [&](uint32_t backendId, const char* buildId, Qnn_Version_t core, Qnn_Version_t be, const char* soc) {
    printf("  backendId   = %u\n", backendId);
    printf("  buildId     = %s\n", buildId ? buildId : "(null)");
    ver("coreApi   ", core); ver("backendApi", be);
    printf("  socVersion  = %s\n", soc ? soc : "(null)");
  };
  if (bi->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1) {
    auto& x = bi->contextBinaryInfoV1;
    common(x.backendId, x.buildId, x.coreApiVersion, x.backendApiVersion, x.socVersion);
    ver("hwInfoBlob", x.hwInfoBlobVersion); ver("ctxBlob   ", x.contextBlobVersion);
    printf("  hwInfoBlobSize=%u contextBlobSize=%lu\n", x.hwInfoBlobSize, (unsigned long)x.contextBlobSize);
    ng = x.numGraphs; gr = x.graphs;
  } else if (bi->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2) {
    auto& x = bi->contextBinaryInfoV2;
    common(x.backendId, x.buildId, x.coreApiVersion, x.backendApiVersion, x.socVersion);
    ver("hwInfoBlob", x.hwInfoBlobVersion); ver("ctxBlob   ", x.contextBlobVersion);
    printf("  hwInfoBlobSize=%u contextBlobSize=%lu\n", x.hwInfoBlobSize, (unsigned long)x.contextBlobSize);
    ng = x.numGraphs; gr = x.graphs;
  } else {
    auto& x = bi->contextBinaryInfoV3;
    common(x.backendId, x.buildId, x.coreApiVersion, x.backendApiVersion, x.socVersion);
    ver("ctxBlob   ", x.contextBlobVersion);
    printf("  socModel(enum) = %u   contextBlobSize=%lu  numContextTensors=%u\n", x.socModel,
           (unsigned long)x.contextBlobSize, x.numContextTensors);
    if (x.contextMetadata && x.contextMetadataSize >= sizeof(QnnHtpSystemContext_ContextBlobInfo_t)) {
      auto* cb = (QnnHtpSystemContext_ContextBlobInfo_t*)x.contextMetadata;
      printf("  HTP context metadata: version=%d dspArch=%u\n", (int)cb->version,
             cb->contextBinaryContextBlobInfoV1.dspArch);
    } else {
      printf("  HTP context metadata: (none, size=%u)\n", x.contextMetadataSize);
    }
    ng = x.numGraphs; gr = x.graphs;
  }
  printGraphs(ng, gr, io);
  return true;
}

// ----------------------------------------------------------------------------
// backend interface + run
// ----------------------------------------------------------------------------
static void logCb(const char* fmt, QnnLog_Level_t lvl, uint64_t, va_list args) {
  if (lvl <= QNN_LOG_LEVEL_WARN) { fprintf(stderr, "[qnn:%d] ", (int)lvl); vfprintf(stderr, fmt, args); }
}

// Synthetic inputs ---------------------------------------------------------
static std::vector<float> makeVisionInput(const TView& v) {
  // deterministic gradient image, normalised with the firmware mean/std (0..255 domain)
  const float mean[3] = {122.77f, 116.75f, 104.09f}, stdv[3] = {68.5f, 66.63f, 70.32f};
  std::vector<float> x(numel(v));
  bool nchw = v.rank == 4 && v.dims[1] == 3;
  uint32_t H = nchw ? v.dims[2] : v.dims[v.rank - 3], W = nchw ? v.dims[3] : v.dims[v.rank - 2];
  for (uint32_t y = 0; y < H; ++y)
    for (uint32_t xx = 0; xx < W; ++xx)
      for (int c = 0; c < 3; ++c) {
        float pix = (float)((xx * 255 / (W - 1) + y * 255 / (H - 1) * (c + 1)) % 256);
        size_t idx = nchw ? ((size_t)c * H + y) * W + xx : ((size_t)y * W + xx) * 3 + c;
        x[idx] = (pix - mean[c]) / stdv[c];
      }
  return x;
}
static std::vector<float> makeTextInput(const std::string& name, size_t n) {
  // CLIP BPE ids for "a photo of a cat": SOT a photo of a cat EOT, zero padded to 77
  const int ids[] = {49406, 320, 1125, 539, 320, 2368, 49407};
  std::vector<float> x(n, 0.f);
  bool mask = name.find("mask") != std::string::npos;
  for (size_t i = 0; i < sizeof(ids) / sizeof(int) && i < n; ++i) x[i] = mask ? 1.f : (float)ids[i];
  return x;
}

int main(int argc, char** argv) {
  if (argc < 3) {
    fprintf(stderr, "usage: %s info|run <model.bin> [--kind vision|text] [--backend lib] [--system lib] [--iters N] [--dump file] [--ids-file f] [--image f]\n", argv[0]);
    return 2;
  }
  std::string mode = argv[1], model = argv[2], kind = "vision", backendLib = "libQnnHtp.so",
              sysLib = "libQnnSystem.so", dump, idsFile, imageFile;
  int iters = 3;
  for (int i = 3; i + 1 < argc; i += 2) {
    std::string k = argv[i];
    if (k == "--kind") kind = argv[i + 1]; else if (k == "--backend") backendLib = argv[i + 1];
    else if (k == "--system") sysLib = argv[i + 1]; else if (k == "--iters") iters = atoi(argv[i + 1]);
    else if (k == "--dump") dump = argv[i + 1];
    else if (k == "--ids-file") idsFile = argv[i + 1]; else if (k == "--image") imageFile = argv[i + 1];
  }

  Mapped m;
  if (!mapFile(model.c_str(), m)) return 2;
  printf("[file] %s  %zu bytes\n", model.c_str(), m.size);

  SysCtx sys;
  std::vector<IoInfo> io;
  bool infoOk = openSystem(sysLib.c_str(), sys) && dumpInfo(sys, m, &io);
  if (mode == "info") return infoOk ? 0 : 3;
  if (!infoOk) fprintf(stderr, "[warn] could not read binary info; continuing to backend load\n");

  // ---- backend ----
  void* lib = dlopen(backendLib.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!lib) { fprintf(stderr, "[backend] dlopen(%s) failed: %s\n", backendLib.c_str(), dlerror()); return 4; }
  using GetProv = Qnn_ErrorHandle_t (*)(const QnnInterface_t***, uint32_t*);
  auto gp = (GetProv)dlsym(lib, "QnnInterface_getProviders");
  if (!gp) { fprintf(stderr, "[backend] no QnnInterface_getProviders\n"); return 4; }
  const QnnInterface_t** provs = nullptr; uint32_t np = 0;
  if (gp(&provs, &np) != QNN_SUCCESS || !np) { fprintf(stderr, "[backend] getProviders failed\n"); return 4; }
  const QnnInterface_t* qi = nullptr;
  for (uint32_t i = 0; i < np; ++i)
    if (provs[i]->apiVersion.coreApiVersion.major == QNN_API_VERSION_MAJOR) { qi = provs[i]; break; }
  if (!qi) { fprintf(stderr, "[backend] no provider with core API major %d\n", QNN_API_VERSION_MAJOR); return 4; }
  auto& f = qi->QNN_INTERFACE_VER_NAME;
  printf("[backend] %s  id=%u name=%s coreApi=%u.%u.%u backendApi=%u.%u.%u\n", backendLib.c_str(),
         qi->backendId, qi->providerName ? qi->providerName : "?",
         qi->apiVersion.coreApiVersion.major, qi->apiVersion.coreApiVersion.minor, qi->apiVersion.coreApiVersion.patch,
         qi->apiVersion.backendApiVersion.major, qi->apiVersion.backendApiVersion.minor, qi->apiVersion.backendApiVersion.patch);

  Qnn_LogHandle_t logger = nullptr;
  if (f.logCreate) f.logCreate(logCb, QNN_LOG_LEVEL_WARN, &logger);

  Qnn_BackendHandle_t backend = nullptr;
  Qnn_ErrorHandle_t e = f.backendCreate(logger, nullptr, &backend);
  if (e != QNN_SUCCESS) { fprintf(stderr, "[backend] backendCreate FAILED 0x%lx\n", (unsigned long)e); return 4; }
  printf("[backend] backendCreate OK\n");

  Qnn_DeviceHandle_t device = nullptr;
  if (f.deviceCreate) {
    e = f.deviceCreate(logger, nullptr, &device);
    if (e != QNN_SUCCESS) {
      fprintf(stderr, "[device] deviceCreate FAILED 0x%lx (%lu)\n", (unsigned long)e, (unsigned long)e);
      fprintf(stderr, "         -> no usable HTP device on this machine (expected on x86 hosts)\n");
      return 4;
    }
    printf("[device] deviceCreate OK\n");
  }

  // ---- diagnostics: which HTP architecture does this device actually have? ----
  if (f.deviceGetPlatformInfo) {
    const QnnDevice_PlatformInfo_t* pi = nullptr;
    if (f.deviceGetPlatformInfo(logger, &pi) == QNN_SUCCESS && pi && pi->version == QNN_DEVICE_PLATFORM_INFO_VERSION_1) {
      for (uint32_t d = 0; d < pi->v1.numHwDevices; ++d) {
        auto& hw = pi->v1.hwDevices[d].v1;
        auto* ext = (QnnHtpDevice_DeviceInfoExtension_t*)hw.deviceInfoExtension;
        if (ext && ext->devType == QNN_HTP_DEVICE_TYPE_ON_CHIP)
          printf("[device] hwDevice[%u] id=%u numCores=%u  HTP arch enum=%d  socModel=%u  vtcm=%zu MB\n", d, hw.deviceId,
                 hw.numCores, (int)ext->onChipDevice.arch, ext->onChipDevice.socModel, ext->onChipDevice.vtcmSize);
        else
          printf("[device] hwDevice[%u] id=%u numCores=%u (no HTP extension info)\n", d, hw.deviceId, hw.numCores);
      }
      if (f.deviceFreePlatformInfo) f.deviceFreePlatformInfo(logger, pi);
    } else {
      printf("[device] deviceGetPlatformInfo unavailable\n");
    }
  }
  if (f.contextValidateBinary) {
    e = f.contextValidateBinary(backend, device, nullptr, m.data, m.size);
    printf("[validate] QnnContext_validateBinary -> 0x%lx (%lu) %s\n", (unsigned long)e, (unsigned long)e,
           e == QNN_SUCCESS ? "COMPATIBLE" : "NOT ACCEPTED (see QNN_CONTEXT_ERROR_* in QnnContext.h)");
  }

  Qnn_ContextHandle_t ctx = nullptr;
  auto t0 = std::chrono::steady_clock::now();
  e = f.contextCreateFromBinary(backend, device, nullptr, m.data, m.size, &ctx, nullptr);
  double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  if (e != QNN_SUCCESS) {
    fprintf(stderr, "[context] contextCreateFromBinary FAILED: error=0x%lx (%lu) after %.1f ms\n",
            (unsigned long)e, (unsigned long)e, ms);
    return 5;
  }
  printf("[context] contextCreateFromBinary OK  (%.1f ms)\n", ms);

  if (io.empty()) { fprintf(stderr, "[graph] no graph info available\n"); return 6; }
  Qnn_GraphHandle_t graph = nullptr;
  e = f.graphRetrieve(ctx, io[0].graphName.c_str(), &graph);
  if (e != QNN_SUCCESS) { fprintf(stderr, "[graph] graphRetrieve FAILED 0x%lx\n", (unsigned long)e); return 6; }
  printf("[graph] graphRetrieve OK (%s)\n", io[0].graphName.c_str());

  // ---- build I/O tensors with client buffers ----
  std::vector<Qnn_Tensor_t> ins = io[0].in, outs = io[0].out;
  std::vector<std::vector<uint8_t>> inBuf(ins.size()), outBuf(outs.size());
  for (size_t i = 0; i < outs.size(); ++i) {
    TView v = view(outs[i]);
    outBuf[i].assign(numel(v) * dtypeBytes(v.dtype), 0);
    Qnn_ClientBuffer_t cb = {outBuf[i].data(), (uint32_t)outBuf[i].size()};
    if (outs[i].version == QNN_TENSOR_VERSION_2) { outs[i].v2.memType = QNN_TENSORMEMTYPE_RAW; outs[i].v2.clientBuf = cb; }
    else { outs[i].v1.memType = QNN_TENSORMEMTYPE_RAW; outs[i].v1.clientBuf = cb; }
  }

  // ---- samples: each sample is one full set of input tensors (as float vectors) ----
  std::vector<std::vector<std::vector<float>>> samples;  // [sample][input][elem]
  if (kind == "text") {
    std::vector<std::vector<int>> rows;
    if (!idsFile.empty()) {
      FILE* fp = fopen(idsFile.c_str(), "r");
      if (!fp) { perror("ids-file"); return 2; }
      char line[8192];
      while (fgets(line, sizeof line, fp)) {
        std::vector<int> r;
        for (char* t = strtok(line, ", \t\r\n"); t; t = strtok(nullptr, ", \t\r\n")) r.push_back(atoi(t));
        if (!r.empty()) rows.push_back(r);
      }
      fclose(fp);
    } else {
      rows.push_back({49406, 320, 1125, 539, 320, 2368, 49407});  // "a photo of a cat"
    }
    for (auto& r : rows) {
      std::vector<std::vector<float>> one;
      for (size_t i = 0; i < ins.size(); ++i) {
        TView v = view(ins[i]);
        size_t n = numel(v);
        bool mask = std::string(v.name ? v.name : "").find("mask") != std::string::npos;
        std::vector<float> x(n, 0.f);
        // attention_mask: 1 up to and including first EOT (49407), 0 for padding
        size_t eot = r.size();
        for (size_t k = 0; k < r.size(); ++k) if (r[k] == 49407) { eot = k; break; }
        for (size_t k = 0; k < r.size() && k < n; ++k) x[k] = mask ? (k <= eot ? 1.f : 0.f) : (float)r[k];
        one.push_back(std::move(x));
      }
      samples.push_back(std::move(one));
    }
  } else {
    TView v = view(ins[0]);
    std::vector<float> x;
    if (!imageFile.empty()) {  // raw float32, already preprocessed, layout == graph layout
      FILE* fp = fopen(imageFile.c_str(), "rb");
      if (!fp) { perror("image"); return 2; }
      x.resize(numel(v));
      size_t got = fread(x.data(), 4, x.size(), fp);
      fclose(fp);
      if (got != x.size()) { fprintf(stderr, "[input] %s has %zu floats, need %zu\n", imageFile.c_str(), got, x.size()); return 2; }
    } else {
      x = makeVisionInput(v);
    }
    samples.push_back({x});
  }

  std::vector<double> lat;
  std::vector<float> allOut;
  for (size_t si = 0; si < samples.size(); ++si) {
    for (size_t i = 0; i < ins.size(); ++i) {
      TView v = view(ins[i]);
      inBuf[i] = encode(v, samples[si][i]);
      Qnn_ClientBuffer_t cb = {inBuf[i].data(), (uint32_t)inBuf[i].size()};
      if (ins[i].version == QNN_TENSOR_VERSION_2) { ins[i].v2.memType = QNN_TENSORMEMTYPE_RAW; ins[i].v2.clientBuf = cb; }
      else { ins[i].v1.memType = QNN_TENSORMEMTYPE_RAW; ins[i].v1.clientBuf = cb; }
    }
    for (int it = 0; it < iters; ++it) {
      auto a = std::chrono::steady_clock::now();
      e = f.graphExecute(graph, ins.data(), (uint32_t)ins.size(), outs.data(), (uint32_t)outs.size(), nullptr, nullptr);
      double d = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
      if (e != QNN_SUCCESS) { fprintf(stderr, "[exec] graphExecute FAILED 0x%lx on sample %zu iter %d\n", (unsigned long)e, si, it); return 6; }
      lat.push_back(d);
    }
    for (size_t i = 0; i < outs.size(); ++i) {
      TView v = view(outs[i]);
      auto y = decode(v, outBuf[i].data(), numel(v));
      double s2 = 0, mn = 1e30, mx = -1e30; size_t bad = 0;
      for (float z : y) { if (!std::isfinite(z)) { ++bad; continue; } s2 += (double)z * z; mn = std::min<double>(mn, z); mx = std::max<double>(mx, z); }
      printf("[out] sample=%zu %s n=%zu L2=%.5f min=%.5f max=%.5f nonfinite=%zu first8:", si, v.name, y.size(), std::sqrt(s2), mn, mx, bad);
      for (size_t k = 0; k < 8 && k < y.size(); ++k) printf(" %.4f", y[k]);
      printf("\n");
      if (i == 0) allOut.insert(allOut.end(), y.begin(), y.end());
    }
    fflush(stdout);
  }
  printf("[exec] graphExecute OK  samples=%zu  latencies(ms):", samples.size());
  for (double d : lat) printf(" %.2f", d);
  printf("\n");
  if (!dump.empty()) {
    FILE* fp = fopen(dump.c_str(), "wb"); fwrite(allOut.data(), 4, allOut.size(), fp); fclose(fp);
    printf("[out] wrote %s (%zu floats)\n", dump.c_str(), allOut.size());
  }

  if (f.contextFree) f.contextFree(ctx, nullptr);
  if (device && f.deviceFree) f.deviceFree(device);
  if (f.backendFree) f.backendFree(backend);
  return 0;
}
