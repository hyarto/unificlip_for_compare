# UniFi CLIP · 8 Gen 3 NPU HTTP API(QNN 常驻版)

把 `TextEncoder.bin` / `SmartDetect_encoder.bin` 两个 QNN context binary 在骁龙 8 Gen 3(HTP v75)上的推理封装成 HTTP 接口。

**QNN 常驻**:服务启动时一次性完成 `backendCreate → deviceCreate → contextCreateFromBinary → graphRetrieve`,
两个 context 一直留在 NPU 上;每个请求只做 `QnnGraph_execute`,不再像旧版那样每次拉起 `qnn-net-run` 重新加载 context(视觉 context 约 600 MB)。
实现见 [`../native/unifyclip_qnn.cpp`](../native/unifyclip_qnn.cpp)(C++,编成 `libunifyclip_qnn.so`)和 [`../unifyclip_resident.py`](../unifyclip_resident.py)(ctypes 封装);
HTTP 层 `server.py` 只依赖 Python 标准库 + Pillow。

- 嵌入维度 **768**(图像、文本在同一空间,可直接算余弦相似度)
- 同一时刻只有一个请求占用 NPU(全局锁),其余请求排队;JSON 解析、图片解码/预处理仍可并行
- 文本嵌入带 LRU 缓存(默认 4096 条),相同文本不会再跑 NPU
- NPU **burst 模式**:有请求时 HTP 进入 performance/turbo(DCVS v3 + RPC polling),空闲 3 s 后自动回落省电,常驻不会一直高频
- 监听 `0.0.0.0`,不限制来源 IP(默认无鉴权,仅限内网/Tailscale 使用)
- 实测延迟(设备本机回环,8 Gen 3,服务端处理耗时):

| 操作 | 旧版(每次 `qnn-net-run`) | 常驻版 |
|---|---|---|
| 单条文本(未命中缓存) | 0.7 – 1 s | **≈ 5 ms** |
| 3 条文本一批 | ≈ 0.8 s | **≈ 23 ms** |
| 单张图片(含 JPEG 解码 + 预处理) | 1 – 1.2 s | **≈ 70 – 120 ms**(NPU 纯执行约 25 ms) |
| 3 张图片一批 | ≈ 1.5 s | **≈ 210 ms** |
| `/v1/classify`(3 图 × 3 标签) | ≈ 3 s | **≈ 215 ms** |
| 服务启动(加载两个 context) | – | **< 1 s** |

  经 Tailscale 远程访问时,总耗时主要取决于网络(传图片的上行带宽),请尽量传缩小后的 JPEG。
  常驻版嵌入与 `qnn-net-run` 结果逐位一致(与仓库里 `results/*.f32` 参考向量余弦相似度 = 1.000000)。

## 启动 / 运维

设备(root)上,服务已经以 systemd 服务方式安装并开机自启、崩溃自动重启:

```bash
systemctl status unifyclip-api         # 状态
systemctl restart unifyclip-api        # 重启
tail -f /data/local/tmp/unifyclip/8gen3/api/api.log
curl http://127.0.0.1:8080/health
```

首次部署 / 重新安装:

```bash
cd /data/local/tmp/unifyclip/8gen3
./service.sh install      # 写入 /etc/systemd/system/unifyclip-api.service 并 enable --now
./service.sh uninstall    # 卸载
# 不用 systemd 的话:
./service.sh start|stop|restart|status|logs
# 或前台调试:  ./api/run_api.sh
```

`run_api.sh` 会在启动 python **之前**设置 `LD_LIBRARY_PATH` / `ADSP_LIBRARY_PATH`(常驻引擎在进程内 `dlopen` HTP 后端,必须提前设好)。可用环境变量覆盖:

| 变量 | 默认 | 说明 |
|---|---|---|
| `UNIFYCLIP_API_HOST` / `UNIFYCLIP_API_PORT` | `0.0.0.0` / `8080` | 监听地址(不限 IP) |
| `UNIFYCLIP_API_KEY` | 空(不鉴权) | 设置后除 `/health` 外都需要密钥 |
| `UNIFYCLIP_ENGINE` | `resident` | `netrun` = 回退到旧的每次 `qnn-net-run`(很慢,仅调试对比用) |
| `UNIFYCLIP_BURST` | `1` | NPU 忙时 performance 模式、空闲回落;`0` 关闭 |
| `UNIFYCLIP_IDLE_MS` | `3000` | 空闲多久后 NPU 回落 |
| `UNIFYCLIP_ALLOW_URL` | `0` | `1` 时允许 `{"url": "http(s)://..."}` 作为图片输入(有 SSRF 风险,默认关) |
| `UNIFYCLIP_MAX_BATCH` | `32` | 单次请求最多的文本/图片条数 |
| `UNIFYCLIP_MAX_BODY` | `33554432` | 请求体上限(字节) |
| `UNIFYCLIP_TEXT_CACHE` | `4096` | 文本嵌入缓存条数 |
| `UNIFYCLIP_NATIVE_LIB` | `../native/libunifyclip_qnn.so` | 原生库路径 |
| `UNIFYCLIP_MODELS` / `QNN_LIB_DIR` / `QNN_SKEL_DIR` / `PYTHONPATH` | 见 `run_api.sh` | 模型、QNN 库(QAIRT 2.52 `libQnnHtp.so` + `libQnnSystem.so` + V75 stub/skel)、Pillow 位置 |

内存:两个 context 常驻约 0.9 GB(设备共 7 GB);若同机还跑着 llama-server 等大模型导致内存吃紧,可先停掉它们。

> 本服务没有 TLS、默认没有鉴权。请只在内网 / Tailscale 上暴露,需要时设置 `UNIFYCLIP_API_KEY`。
> 当前测试设备在 Tailscale 内的地址为 `http://100.66.243.44:8080`(仅 tailnet 内可达)。

### 重新编译原生库(一般不需要,仓库里带了编好的 aarch64 `.so`)

```bash
# x86 Linux 交叉编译:apt install g++-aarch64-linux-gnu
# 头文件:QAIRT SDK 的 include/QNN,或 Qualcomm 官方仓库 github.com/qualcomm/geniex-qairt-plugin/qnn-api/include
QNN_INCLUDE=/path/to/include ./native/build_native.sh
```

`.so` 静态链接 libstdc++/libgcc,只依赖设备自带 glibc ≥ 2.35(源码里提供了 `arc4random` 的私有实现,避免引用 glibc 2.36 符号)。

## 鉴权

设置了 `UNIFYCLIP_API_KEY` 时,请求头带 `Authorization: Bearer <key>` 或 `X-API-Key: <key>`,否则返回 `401`。

## 通用约定

- 请求体 `application/json`(`/v1/embeddings/image` 另外支持直接上传原始图片,见下)
- **图片输入**:纯 base64 字符串、`data:image/...;base64,...` URI、`{"base64": "..."}`,或(需开启)`{"url": "..."}`。支持 Pillow 能解码的格式(JPEG/PNG/WebP/...)
- 图片预处理与固件一致:居中 letterbox 到 224×224(边缘填 0)→ `(x-mean)/std` → NHWC float32
- 文本使用 OpenAI CLIP BPE 分词,上下文长度 77,超长会被截断
- 错误响应:`{"error": {"code": "...", "message": "..."}}`,状态码 `400/401/404/405/413/500`
- 响应里的 `latency_ms` 是服务端处理耗时(含 NPU)

## 接口

### `GET /health`
免鉴权,检查模型文件是否存在。→ `{"status":"ok","models_present":true,"engine":"resident"}`

### `GET /v1/info`
服务信息、限制、统计(请求数、NPU 累计秒数、缓存命中数等)。

### `POST /v1/embeddings/text`

```json
{"texts": ["a photo of a cat", "a photo of a dog"], "normalize": true, "encoding_format": "float"}
```

| 字段 | 说明 |
|---|---|
| `texts` | 字符串或字符串数组(必填) |
| `normalize` | 是否 L2 归一化,默认 `true` |
| `encoding_format` | `float`(默认,JSON 数组)或 `base64`(小端 float32 的 base64,体积更小) |

响应:

```json
{"model":"unifyclip-text","dim":768,
 "data":[{"index":0,"text":"a photo of a cat","embedding":[0.01, ...]}],
 "normalized":true,"encoding_format":"float","latency_ms":697.6}
```

### `POST /v1/embeddings/image`

JSON 方式(可批量):

```json
{"images": ["<base64>", "<base64>"], "normalize": true}
```

或直接上传一张图片(单张):

```bash
curl -X POST http://HOST:8080/v1/embeddings/image -H 'Content-Type: image/jpeg' --data-binary @cat.jpg
```

响应格式同文本接口(`model` 为 `unifyclip-vision`,无 `text` 字段)。

### `POST /v1/match`
图文余弦相似度矩阵。

```json
{"images": ["<b64 cat>", "<b64 dog>"], "texts": ["a photo of a cat", "a photo of a dog"], "probabilities": true}
```

响应:

```json
{"texts":[...],
 "similarity":[[0.3149,0.1993],[0.1982,0.2969]],      // [图][文]
 "best_text_per_image":[0,1],
 "probabilities":[[...],[...]],                      // 仅 probabilities=true 时;softmax(100*cos)
 "latency_ms":2009.1}
```

### `POST /v1/classify`
零样本分类。

```json
{"images": ["<base64>"], "labels": ["cat","dog","car","bird"], "template": "a photo of {}", "top_k": 3}
```

`template` 默认 `a photo of {}`(必须含 `{}`),`top_k` 默认 5。响应:

```json
{"results":[[{"label":"dog","probability":0.99996,"similarity":0.3019}, ...]],"latency_ms":3150.0}
```

概率为 `softmax(100 * cosine)`(CLIP 常用 logit scale);仅作相对参考。

## 示例

```bash
B=http://100.66.243.44:8080

# 文本嵌入
curl -s $B/v1/embeddings/text -H 'Content-Type: application/json' -d '{"texts":["a photo of a cat"]}'

# 零样本分类
IMG=$(base64 -w0 dog.jpg)
curl -s $B/v1/classify -H 'Content-Type: application/json' \
  -d "{\"images\":[\"$IMG\"],\"labels\":[\"cat\",\"dog\",\"car\"]}"
```

```python
import base64, json, urllib.request

B = "http://100.66.243.44:8080"
def post(path, obj, key=None):
    h = {"Content-Type": "application/json"}
    if key: h["Authorization"] = "Bearer " + key
    r = urllib.request.urlopen(urllib.request.Request(B + path, json.dumps(obj).encode(), h), timeout=120)
    return json.load(r)

b64 = lambda p: base64.b64encode(open(p, "rb").read()).decode()
r = post("/v1/match", {"images": [b64("cat.jpg"), b64("dog.jpg")],
                       "texts": ["a photo of a cat", "a photo of a dog"]})
print(r["similarity"], r["best_text_per_image"])
```

```js
// Node 18+
const r = await fetch("http://100.66.243.44:8080/v1/embeddings/text", {
  method: "POST", headers: {"Content-Type": "application/json"},
  body: JSON.stringify({texts: ["a photo of a cat"]}),
});
const {data} = await r.json();   // data[0].embedding -> 768 floats
```

## 实测结果(真机 8 Gen 3)

猫/狗/汽车三张图 × `a photo of a cat/dog/car`,与 x86 模拟器结果一致:

|        | cat | dog | car |
|---|---:|---:|---:|
| 猫图 | **0.3149** | 0.1993 | 0.1373 |
| 狗图 | 0.1982 | **0.2969** | 0.1610 |
| 汽车图 | 0.1054 | 0.1072 | **0.2555** |

## 限制 / 注意

- 已做 QNN 常驻:延迟 = 解码/预处理(Pillow,在 CPU 上)+ 纯 `graphExecute`。单图纯 NPU 执行约 25 ms,其余主要是大图 JPEG 解码与缩放;客户端先把图缩小到 ≈ 640px 再传,可以明显降低总耗时和上行流量。
- 一次请求里的多条文本/图片在 NPU 上是逐条执行(图的 batch 维为 1),NPU 由全局锁串行使用。
- 预处理(letterbox 居中、填 0)与 attention_mask(到第一个 EOT 为 1)沿用此前的假设,固件并无文档。
- 没有 TLS、没有限流;只做了简单密钥鉴权。进程崩溃由 systemd 自动拉起(3 s 内恢复,重新加载两个 context 不到 1 s);设备重启后自动启动。
- 若 NPU 被其他进程占满或 DSP 子系统重启(SSR),推理会返回 `500 inference_failed`,重启服务即可(`systemctl restart unifyclip-api`)。
- `GET /v1/info` 的 `engine` 字段可查看常驻引擎状态(context 加载耗时、累计调用数、平均 NPU 执行耗时)。
- 冒烟 + 压测脚本:`python3 tests/smoke_test.py --base http://HOST:8080 --images cat.jpg dog.jpg car.jpg`。
