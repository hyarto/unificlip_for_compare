# UniFi CLIP · 8 Gen 3 NPU HTTP API

把 `TextEncoder.bin` / `SmartDetect_encoder.bin` 两个 QNN context binary 在骁龙 8 Gen 3(HTP v75)上的推理封装成 HTTP 接口。
`server.py` 只依赖 Python 标准库 + Pillow,推理由 [`../unifyclip_8gen3.py`](../unifyclip_8gen3.py) 调用设备自带的 `qnn-net-run`(QAIRT 2.52)完成。

- 嵌入维度 **768**(图像、文本在同一空间,可直接算余弦相似度)
- 同一时刻只有一个请求占用 NPU(全局锁),其余请求排队;JSON 解析、图片预处理仍可并行
- 文本嵌入带 LRU 缓存(默认 4096 条),相同文本不会再跑 NPU
- 实测延迟(真机,包含每次 `qnn-net-run` 加载 context):文本约 0.7–1 s/次,图像约 1–1.2 s/次;一个请求里多条会合并成一次 `qnn-net-run`,批量更划算

## 启动

```bash
# 设备上(root)
cd /data/local/tmp/unifyclip/8gen3/api
nohup setsid ./run_api.sh > api.log 2>&1 < /dev/null &
curl http://127.0.0.1:8080/health
```

`run_api.sh` 的默认路径与 `run_8gen3.sh` 相同,可用环境变量覆盖:

| 变量 | 默认 | 说明 |
|---|---|---|
| `UNIFYCLIP_API_HOST` / `UNIFYCLIP_API_PORT` | `0.0.0.0` / `8080` | 监听地址 |
| `UNIFYCLIP_API_KEY` | 空(不鉴权) | 设置后除 `/health` 外都需要密钥 |
| `UNIFYCLIP_ALLOW_URL` | `0` | `1` 时允许 `{"url": "http(s)://..."}` 作为图片输入(有 SSRF 风险,默认关) |
| `UNIFYCLIP_MAX_BATCH` | `32` | 单次请求最多的文本/图片条数 |
| `UNIFYCLIP_MAX_BODY` | `33554432` | 请求体上限(字节) |
| `UNIFYCLIP_TEXT_CACHE` | `4096` | 文本嵌入缓存条数 |
| `UNIFYCLIP_MODELS` / `QNN_LIB_DIR` / `QNN_SKEL_DIR` / `PYTHONPATH` | 见 `run_api.sh` | 模型、QNN 库、Pillow 位置 |

停止:`kill $(ps | grep '[s]erver.py' | awk '{print $1}')`(设备是 BusyBox,`ps` 无 `aux`)。

> 本服务没有 TLS。生产环境建议只在内网 / Tailscale 上暴露,并设置 `UNIFYCLIP_API_KEY`。
> 当前测试设备在 Tailscale 内的地址为 `http://100.66.243.44:8080`(仅 tailnet 内可达)。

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
免鉴权,检查模型文件是否存在。→ `{"status":"ok","models_present":true}`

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

## 实测结果(真机 8 Gen 3,经 Tailscale 调用)

猫/狗/汽车三张图 × `a photo of a cat/dog/car`,与 x86 模拟器结果一致:

|        | cat | dog | car |
|---|---:|---:|---:|
| 猫图 | **0.3149** | 0.1993 | 0.1373 |
| 狗图 | 0.1982 | **0.2969** | 0.1610 |
| 汽车图 | 0.1054 | 0.1072 | **0.2555** |

## 限制 / 注意

- 每次推理都由 `qnn-net-run` 重新加载 context(约 0.5–1 s),所以单条请求延迟不是纯 NPU 时间(文本约 22 ms、视觉约 179 ms)。要降到纯推理延迟,需要把 QNN C API 常驻封装(如 `qnn_probe/src` 的 C++ 加载器 + 常驻进程),本服务未做。
- 预处理(letterbox 居中、填 0)与 attention_mask(到第一个 EOT 为 1)沿用此前的假设,固件并无文档。
- 没有 TLS、没有限流;只做了简单密钥鉴权。进程崩溃/设备重启后需要手动重启(`run_api.sh`)。
- Android 设备若休眠,NPU 请求可能变慢;测试时可 `svc power stayon true`。
