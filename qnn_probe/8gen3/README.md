# 8 Gen 3 (SM8650, HTP v75) 真机推理

**结论:能跑。** 两个从 UNVR-AI8 6.0.11 提取的、为 HTP **v73** 编译的 context binary(`TextEncoder.bin`、`SmartDetect_encoder.bin`),
在 Snapdragon 8 Gen 3 板子(`sq8gen3-board`,HTP v75,`libQnnHtp.so` 2.52 + `libQnnHtpV75Stub/Skel`)的**真实 Hexagon NPU** 上加载并推理成功。

## 实测结果

| 项目 | 结果 |
|---|---|
| `QnnContext_createFromBinary` | 成功(vision 约 0.13 s,text 约 0.04 s;不含设备初始化) |
| `QnnGraph_execute` | status 0x0 |
| 文本编码器稳态延迟(50 次) | **约 22 ms** / 次(x86 模拟器 ≈ 21 s) |
| 视觉编码器稳态延迟(20 次) | **约 179 ms** / 次(x86 模拟器 ≈ 300 s) |
| 输出 | `[1,768]` FP32,无 NaN/Inf |
| 与 x86 模拟器输出的一致性(同样的输入) | 余弦 0.999997–1.000000,逐元素最大差 ≤ 0.012 |
| 图文匹配(猫/狗/车 × 3 句) | 对角线最大,见下 |

|          | a photo of a cat | a photo of a dog | a photo of a car |
|----------|-----------------:|-----------------:|-----------------:|
| 猫图      | **0.3149** | 0.1993 | 0.1373 |
| 狗图      | 0.1982 | **0.2969** | 0.1610 |
| 汽车图    | 0.1054 | 0.1072 | **0.2555** |

(x86 模拟器: 0.3150/0.2971/0.2556,差异在 1e-3 以内。)

原始日志、输出向量在 `results/`;延迟取自日志里 `QnnGraph_execute started/done` 的时间戳(`results/bench_*_8gen3_hw.log`)。

### 需要注意的地方

- 日志里有一条警告:`No op packages found for architecture 75; falling back to no-arch fail-guard bucket`。
  即 v73 的 binary 在 v75 上走的是兼容路径,**能用,但不是为 v75 优化过的**;性能和精度只测了上面这些,没有做大规模评估。
- 只有 3 图 × 3 句的样本,只能说明"功能正常、数值与模拟器一致",不能当作精度评测。
- 预处理(居中 letterbox、填充 0)和 attention_mask(到第一个 EOT 为 1)仍是沿用 x86 阶段的**假设**,固件的真实规则未知。
- 运行时用的是设备上已有的 QAIRT 2.52 后端库(`/data/local/tmp/yolo26/q252/lib`、`.../skel`)和 2.36 版 `qnn-net-run` 前端;
  binary 由 2.38 生成。库文件属于 Qualcomm SDK,未放进仓库。
- 设备是 Linux(qti-distro,glibc 2.27)而不是标准 Android,所以没用 `adb`、`build_android.sh`;而且沙箱里没有 QNN 头文件,
  **C++ 的 `qnn_clip_probe` 没有在设备上编译/运行过**,真机测试用的是设备自带的 `qnn-net-run`。

## 文件

```
unifyclip_8gen3.py      设备端推理代码(仅标准库 + Pillow):分词 + 图片预处理 + 调 qnn-net-run + 余弦相似度
run_8gen3.sh            设置环境变量的包装脚本(路径按本设备写的,按需修改)
bpe_simple_vocab_16e6.txt.gz   CLIP BPE 词表(openai/CLIP,MIT)
run_text_netrun.sh / run_vision_netrun.sh / bench.sh   直接用 qnn-net-run 的最小复现脚本
results/                真机日志、输出向量(*_8gen3.f32)、输入列表
```

## 用法(在设备上)

```bash
export UNIFYCLIP_MODELS=/data/local/tmp/unifyclip      # 放 TextEncoder.bin 和 SmartDetect_encoder.bin
export QNN_LIB_DIR=/data/local/tmp/yolo26/q252/lib      # libQnnHtp.so + libQnnHtpV75Stub.so (QAIRT >= 2.38)
export QNN_SKEL_DIR=/data/local/tmp/yolo26/q252/skel    # libQnnHtpV75Skel.so
export PYTHONPATH=/data/local/tmp/vlproxy/pylibs        # 提供 Pillow

./run_8gen3.sh match --images cat.jpg dog.jpg car.jpg \
    --texts "a photo of a cat" "a photo of a dog" "a photo of a car"
./run_8gen3.sh text "a photo of a cat" --out txt.json
./run_8gen3.sh image cat.jpg --out img.json
```

这个 Python 封装每次调用都会启动一次 `qnn-net-run`(含加载 context,实测 text ≈ 0.7 s、vision ≈ 1.6 s 的 wall time),
适合验证和离线批处理;要做常驻低延迟服务,应该直接用 QNN C API 在进程内加载一次 context(参见上级目录的 `src/qnn_clip_probe.cpp`)。
单次 `qnn-net-run` 可以批量处理多个输入(`--input_list` 多行),脚本已经这样做。

内存:视觉模型约 600 MB,文本约 250 MB 的 context binary;测试时为腾出内存暂停了设备上的 llama-server / vl-proxy,测完已恢复。


## HTTP API

设备上的 HTTP 接口(嵌入 / 图文匹配 / 零样本分类)见 [`api/API.md`](api/API.md),服务代码为 `api/server.py`,用 `api/run_api.sh` 启动。
