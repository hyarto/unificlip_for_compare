# QNN 加载 / 推理测试:UNVR-AI8 6.0.11 的 CLIP context binary

本目录测试 prerelease `unvr-ai8-6.0.11-clip-qnn-1.0.5` 里提取的两个 QNN context binary
(`SmartDetect_encoder.bin` = clip-vision,`TextEncoder.bin` = clip-text),并提供可复用的加载 / 推理代码。

## 结论(先看这个)

| 问题 | 结果 | 依据 |
|---|---|---|
| 文件是不是有效的 QNN context binary? | **是** | 官方 `libQnnSystem.so`(QNN 2.52)成功解析出元数据和 I/O 张量 |
| 能被 QNN 加载吗? | **能,但仅验证了 x86 HTP *模拟器*后端** | `QnnContext_createFromBinary` 成功(0.2–0.5 s) |
| 能推理吗? | **能,同样只是在模拟器上** | `QnnGraph_execute` 成功,输出 `[1,768]`,无 NaN/Inf,结果可复现 |
| 推理结果有意义吗? | **有** | 3 图 × 3 文本相似度矩阵,每张图都与对应文字最相似(见下) |
| **8 Gen 3 真机能运行吗?** | **能(已在真机 HTP v75 上验证)** | 见 [`8gen3/`](8gen3/README.md):加载成功,文本 ≈22 ms、视觉 ≈179 ms,输出与 x86 模拟器余弦 ≥0.999997 |

**更新:** 8 Gen 3 真机(HTP v75)已验证,见 [`8gen3/README.md`](8gen3/README.md)。下文"模拟器"部分是此前 x86 阶段的记录,保留作对照;其中"未验证 / 不能保证"的说法已被真机结果取代。

### 在模拟器上的数值验证

输入:3 张测试图(猫/狗/红色汽车)和 3 句文字 `a photo of a cat/dog/car`(用 CLIP BPE 分词),余弦相似度:

|          | a photo of a cat | a photo of a dog | a photo of a car |
|----------|-----------------:|-----------------:|-----------------:|
| 猫图      | **0.3150** | 0.1994 | 0.1374 |
| 狗图      | 0.1984 | **0.2971** | 0.1614 |
| 汽车图    | 0.1053 | 0.1071 | **0.2556** |

对角线最大,数值在典型 CLIP 范围(0.2–0.35)。这说明 vision / text 两个编码器共享同一个嵌入空间,且在模拟器上数值行为正常。
原始输出在 `results/`,可以用 `scripts/similarity_check.py` 重新计算。

模拟器延迟(x86,2 核,仅供参考,**不代表真机性能**):文本编码器约 21 s/次,视觉编码器约 300 s/次。

## 与仓库 README 不一致的地方

用 `libQnnSystem` 读出的真实 I/O:

| 模型 | 图名 | 输入 | 输出 |
|---|---|---|---|
| `SmartDetect_encoder.bin` | `ViT_L_Laion_14_fp16` | `pixel_values` **FLOAT_32 `[1,224,224,3]`(NHWC)** | `output` FLOAT_32 `[1,768]` |
| `TextEncoder.bin` | `textual_fix_shape` | `input_ids` **INT_32** `[1,77]`、`attention_mask` **INT_32** `[1,77]` | `output` FLOAT_32 `[1,768]` |

- **文本编码器的输入是 `INT_32`**,而 release README / `model_config` 写的是 FP32。按 FP32 喂数据会得到错误结果,请以二进制里的类型为准。本工具按张量 dtype 自动编码。
- 两个 context 的 `buildId = v2.38.0.250901140452_125126`,`backendId = 6`(HTP),**`dspArch = 73`**,`socModel = 0`(生成时没有指定具体 SoC),二进制内编译参数含 `min_arch=73`。

## 关于 8 Gen 3

- 这两个 binary 是为 **HTP V73** 编译的(QCS8550 / SM8550,也就是 8 Gen 2 同代)。
- 骁龙 8 Gen 3(SM8650)的 NPU 是 **HTP V75**,不是 V73。
- Qualcomm 官方文档(AI Hub FAQ)的说法是:为旧架构生成的 context binary "通常可以在新芯片上使用,但性能可能下降";反过来(binary 比设备架构新)会报错。这是**经验性描述,不是兼容性保证**。
- **模拟器不能回答这个问题**:x86 模拟器自己报告的架构是 `68`(socModel=30),`QnnContext_validateBinary` 在模拟器上也不被支持(返回 1000),但它依然接受并运行了这个 V73 binary——说明模拟器**不检查架构兼容性**。
- context binary 是编译后的产物,**无法在没有原始模型/图的情况下重新编译成 V75**。如果你的手机拒绝加载,没有简单的补救办法。
- 运行时也要用较新的 QAIRT:二进制由 2.38 生成,我用 2.52 的运行时加载成功(只有一个 "Pickle and software version mismatch" 警告)。真机请用 QAIRT ≥ 2.38。

要在 8 Gen 3 上验证,用 `run_on_device.sh`(见下)。最先看输出里的两行:

```
[device] hwDevice[0] ... HTP arch enum=75 ...        # 设备实际的 HTP 架构
[validate] QnnContext_validateBinary -> 0x0 COMPATIBLE   # 或 NOT ACCEPTED
```

## 内容

```
src/qnn_clip_probe.cpp     C++ 工具:info(解析元数据)/ run(加载 + 推理)
scripts/clip_tokenize.py   CLIP BPE 分词(openai/CLIP simple_tokenizer 的移植,MIT)
scripts/prep_image.py      图片预处理(letterbox 到 224、固件里的 mean/std、NHWC)
scripts/similarity_check.py  图文余弦相似度检查
build_host.sh              x86 主机构建
build_android.sh           Android arm64 交叉编译(未实际执行过,见下)
run_on_device.sh           adb 推送并在手机上运行(未实际执行过,见下)
results/                   本次实测的原始日志和输出向量
```

**不包含**:Qualcomm 的 QNN 头文件和运行库(受 QAIRT SDK 许可约束,请自行从 Qualcomm 获取)、模型文件(在 release 里)。

## 复现

```bash
# 1) 构建(需要 QAIRT SDK 的头文件,include/QNN 目录)
QAIRT_SDK_ROOT=~/qairt/2.38.x ./build_host.sh

# 2) 只解析元数据(不需要硬件)
./build/qnn_clip_probe info TextEncoder.bin --system $QAIRT_SDK_ROOT/lib/x86_64-linux-clang/libQnnSystem.so

# 3) 在 x86 模拟后端上推理
python3 scripts/clip_tokenize.py "a photo of a cat" "a photo of a dog" > ids.txt
python3 scripts/prep_image.py cat.jpg cat.f32
L=$QAIRT_SDK_ROOT/lib/x86_64-linux-clang
LD_LIBRARY_PATH=$L ./build/qnn_clip_probe run TextEncoder.bin --kind text --ids-file ids.txt \
    --system $L/libQnnSystem.so --backend $L/libQnnHtp.so --dump txt.f32
LD_LIBRARY_PATH=$L ./build/qnn_clip_probe run SmartDetect_encoder.bin --kind vision --image cat.f32 \
    --system $L/libQnnSystem.so --backend $L/libQnnHtp.so --dump img.f32
python3 scripts/similarity_check.py img.f32 cat txt.f32 "a photo of a cat,a photo of a dog"
```

本次测试用的 x86 库来自 PyPI `onnxruntime-qnn==2.8.0`(内含 QNN 2.52 的 `libQnnHtp.so` / `libQnnSystem.so`)。
视觉模型在模拟器上一次约 5 分钟,且需要约 1.3 GB 内存。

### 在 8 Gen 3 手机上

```bash
ANDROID_NDK_ROOT=... QAIRT_SDK_ROOT=... ./build_android.sh
QAIRT_SDK_ROOT=... HTP_ARCH=75 MODELS=/path/to/models ./run_on_device.sh
```

`build_android.sh` 和 `run_on_device.sh` **没有在真机或 NDK 环境里运行过**(我的环境没有 NDK 和手机)。
C++ 源码只用 POSIX 的 `dlopen` / `mmap`,理论上可直接用 NDK 编译,但请当作未测试代码,出问题请直接反馈报错。

## 已知限制 / 假设

- **预处理**:固件元数据只写了 `aspect_ratio_pad`、`pad_value=0`;我假设"居中、在归一化之前用像素值 0 填充"。固件实际的填充位置没有文档,不同的填充方式会让嵌入有细微差别。
- **attention_mask**:假设"到第一个 EOT(含)为 1,之后为 0"。固件的实际规则未知。
- 视觉输入的测试图是 Pexels 的免费图片,仅用于功能验证;3 张图的样本量很小,只能说明模型"工作正常",不能用来评估精度。
- 模拟器 ≠ 真机:数值上 HTP 的 fp16 / HMX 行为与模拟器可能有细微差异。
