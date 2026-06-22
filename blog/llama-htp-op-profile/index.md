---
title: "llama.cpp Qualcomm HTP 算子 profile 记录"
date: 2026-04-28T00:00:00+00:00
lastmod: 2026-05-21T00:00:00+08:00
draft: true
description: "记录用 test-backend-ops 和 Hexagon profile 日志测试 Qualcomm HTP 算子 repack 与运行时间的方法"
slug: "llama-cpp-htp-op-profile"
tags: ["llama.cpp", "ggml", "qualcomm", "htp", "profiling"]
categories: ["llama.cpp"]

comments: true
math: true
---

# llama.cpp Qualcomm HTP 算子 profile 记录

- [llama.cpp Qualcomm HTP 算子 profile 记录](#llamacpp-qualcomm-htp-算子-profile-记录)
  - [1. 当前 HTP 支持的算子范围](#1-当前-htp-支持的算子范围)
  - [2. 测试入口](#2-测试入口)
  - [3. 脚本实际跑什么](#3-脚本实际跑什么)
  - [4. pack/repack 计时点](#4-packrepack-计时点)
  - [5. HTP 运行时间](#5-htp-运行时间)
  - [6. 读日志的方法](#6-读日志的方法)
  - [7. 注意事项](#7-注意事项)
  - [8. 本地执行记录](#8-本地执行记录)
  - [9. 扩展到 CPU / GPU / NPU 矩阵乘对比](#9-扩展到-cpu-gpu-npu-矩阵乘对比)
    - [9.1 GPU 侧的关键坑](#91-gpu-侧的关键坑)
    - [9.2 HTP 为什么在这些 shape 上全部不支持](#92-htp-为什么在这些-shape-上全部不支持)
    - [9.3 当前最小验证结果](#93-当前最小验证结果)
    - [9.4 这组脚本现在适合做什么](#94-这组脚本现在适合做什么)
  - [10. 构建修正记录](#10-构建修正记录)

> 代码基线：本地 `llama.cpp` 工作区。

> 说明：这篇记录按当时的测试结果整理，后续如果补新的算子或参数会继续更新。

本文记录 Qualcomm HTP 后端里单个算子的 profile 方法，主要解决一个问题：

- 怎么在 Android 设备上测 `llama.cpp` Qualcomm HTP 后端里一个算子的 **pack/repack 时间** 和 **HTP 执行时间**

本文按这条代码和脚本主线展开：

| 阶段 | 对照位置 | 重点 |
|------|----------|------|
| 算子支持 | `ggml/src/ggml-hexagon/ggml-hexagon.cpp`、DSP 侧 `execute_op(...)` | HTP 后端声明支持哪些 GGML op，以及 dtype / shape 限制在哪里 |
| 构建推送 | `scripts/snapdragon/adb/build-push-profile-htp-op.sh` | 怎么交叉编译 `test-backend-ops` 和 HTP 依赖并推送到设备 |
| 单算子运行 | `scripts/snapdragon/adb/profile-htp-op.sh` | 如何用 `test-backend-ops perf -b HTP0 -o MUL_MAT` 固定 shape 和精度 |
| repack 计时 | `ggml_backend_hexagon_buffer_set_tensor(...)`、`profile-pack` 日志 | host 侧权重 repack 时间从哪里读 |
| HTP 执行时间 | `GGML_HEXAGON_OPMASK`、`GGML_HEXAGON_PROFILE`、`runs - ... us/run` | 如何区分 queue-only 和 queue + compute |

## 1. 当前 HTP 支持的算子范围

先说明一件容易混淆的事：这篇文章默认测的是 `MUL_MAT`，但这不等于 `llama.cpp` 的 HTP 后端只支持 `MUL_MAT`。

按当前代码基线，Hexagon 后端在 host 侧 `supports_op(...)` 和 DSP 侧 `execute_op(...)` 里已经接入了下面这些 GGML 算子：

| 类别 | 当前接入的 GGML 算子 |
|------|----------------------|
| 图结构透传 | `NONE`、`RESHAPE`、`VIEW`、`PERMUTE`、`TRANSPOSE` |
| 二元算子 | `MUL`、`ADD`、`SUB`、`DIV`、`ADD_ID` |
| 矩阵相关 | `MUL_MAT`、`MUL_MAT_ID` |
| 归一化/规约 | `RMS_NORM`、`SCALE`、`SQR`、`SQRT`、`SUM_ROWS`、`CUMSUM` |
| 激活 | `SILU`、`GELU`、`SIGMOID`、`NEG`、`EXP`、`SOFTPLUS`、`SWIGLU`、`SWIGLU_OAI`、`GEGLU` |
| 注意力/位置编码 | `SOFT_MAX`、`ROPE`、`FLASH_ATTN_EXT` |
| 索引/搬运 | `GET_ROWS`、`SET_ROWS`、`CPY`、`CONT`、`REPEAT`、`ARGSORT` |
| 其它 | `SSM_CONV` |

对应代码入口：

- host 侧支持判定：`ggml/src/ggml-hexagon/ggml-hexagon.cpp`
- DSP 侧执行分发：`ggml/src/ggml-hexagon/htp/main.c`

但“接入了”不等于“所有 shape / dtype / layout 都能走 HTP”。当前版本更准确的说法是：

- HTP 支持的是一组 **带约束的部分算子**
- 不满足约束时，图调度会把该算子留给别的后端或 CPU，而不是自动变成 HTP 可跑

最重要的限制可以先记这几条：

- `MUL_MAT`
  - 输出必须是 `f32`
  - `src1` 目前只支持 `f32` 或 `f16`
  - 权重 `src0` 目前支持 `q4_0`、`q8_0`、`iq4_nl`、`mxfp4`、`f16`
  - 量化权重路径要求先进入 HTP repack buffer，所以本文才有单独的 pack/repack 计时意义
  - 当前还限制大 batch / broadcasting，量化路径也限制权重行数
- `MUL_MAT_ID`
  - 目前只支持量化权重 `q4_0`、`q8_0`、`iq4_nl`、`mxfp4`
  - activation 必须是 `f32`
  - expert id 必须是 `i32`
- `FLASH_ATTN_EXT`
  - `Q` 支持 `f16` 或 `f32`
  - `K/V` 目前要求 `f16`
  - mask 目前要求 `f16`
  - sinks 目前要求 `f32`
  - 还限制 `dst->ne[2] == 1 && dst->ne[3] == 1`，也就是 prompt 阶段的部分场景还不能直接走这条 HTP 路径
- `SOFT_MAX`
  - 当前不支持 sinks
  - 行宽较大时还要求 HVX 对齐，否则会拒绝
- `ROPE`
  - 当前只覆盖普通文本路径
  - `mrope` / vision rope 不支持
  - `src0` 目前只支持 `f32`
- `GET_ROWS` / `SET_ROWS` / `SSM_CONV` / 大多数 unary/binary op
  - 也都有明确 dtype 和 contiguous 限制，不是任意 tensor 形状都能下发

所以本文把默认测试对象放在 `MUL_MAT`，原因不是它“唯一支持”，而是：

- 它是 HTP 路径里最核心、最值得单独 profile 的算子
- 它同时包含 host 侧 repack 和 DSP 侧 compute，便于把 pack 时间和运行时间拆开看
- `test-backend-ops` 现有案例里，它也是最方便稳定复现的一类 HTP 性能样本

本地调试环境默认：

- ADB connect：`127.0.0.1:40404`
- 设备后端：`HTP0`
- 默认算子：`MUL_MAT`
- 默认形状：`m=4096,n=1,k=14336,bs=[1,1],nr=[1,1],per=[0,1,2,3]`
- 默认精度组合：`q4_0:f32 q8_0:f32 iq4_nl:f32 mxfp4:f32 f16:f32`

## 2. 测试入口

完整自动流程脚本：

- `scripts/snapdragon/adb/build-push-profile-htp-op.sh`

它会自动执行：

```text
cmake configure
  -> cmake build
  -> cmake install
  -> adb connect
  -> adb push
  -> profile-htp-op.sh 多精度测试
```

最小运行：

```bash
HEXAGON_SDK_ROOT=/root/hexagon \
HEXAGON_TOOLS_ROOT=/root/hexagon/tools/HEXAGON_Tools/19.0.07 \
ANDROID_NDK_ROOT=/root/hexagon/tools/android-ndk-r25c \
PREBUILT_LIB_DIR=android_aarch64 \
H=127.0.0.1 P=40404 \
./scripts/snapdragon/adb/build-push-profile-htp-op.sh
```

这条命令会把完整日志写到：

```text
llama-cpp-code-view/results/htp-build-push-test-<timestamp>.log
```

同时把中间执行命令写到：

```text
llama-cpp-code-view/results/htp-build-push-test-<timestamp>.mmd
```

稳定版命令流程图记录在：

```text
llama-cpp-code-view/blog/llama-htp-op-profile/commands.mmd
```

如果只想在设备侧已有 package 时重跑 profile，可以用：

- `scripts/snapdragon/adb/profile-htp-op.sh`

最小运行：

```bash
H=127.0.0.1 P=40404 ./scripts/snapdragon/adb/profile-htp-op.sh
```

脚本会把日志写到：

```text
llama-cpp-code-view/results/htp-HTP0-MUL_MAT-<timestamp>.log
```

如果要换算子或参数：

```bash
H=127.0.0.1 P=40404 \
OP=MUL_MAT \
PRECISIONS='q4_0:f32 q8_0:f32 iq4_nl:f32 mxfp4:f32 f16:f32' \
M=4096 N=1 K=14336 \
./scripts/snapdragon/adb/profile-htp-op.sh
```

## 3. 脚本实际跑什么

脚本先连接设备：

```bash
adb connect 127.0.0.1:40404
```

然后对 `PRECISIONS` 里的每个 `type_a:type_b` 跑两轮 `test-backend-ops perf`。

以 `q4_0:f32` 为例：

```bash
GGML_HEXAGON_OPMASK=0x1
GGML_HEXAGON_PROFILE=1
GGML_HEXAGON_OPSYNC=1
GGML_HEXAGON_HOSTBUF=0
test-backend-ops perf -b HTP0 -o MUL_MAT \
  -p 'type_a=q4_0,type_b=f32,m=4096,n=1,k=14336,bs=\[1,1\],nr=\[1,1\],per=\[0,1,2,3\]'
```

和：

```bash
GGML_HEXAGON_OPMASK=0x3
GGML_HEXAGON_PROFILE=1
GGML_HEXAGON_OPSYNC=1
GGML_HEXAGON_HOSTBUF=0
test-backend-ops perf -b HTP0 -o MUL_MAT \
  -p 'type_a=q4_0,type_b=f32,m=4096,n=1,k=14336,bs=\[1,1\],nr=\[1,1\],per=\[0,1,2,3\]'
```

两轮含义：

- `OPMASK=0x1`
  - 只走 HTP queue，DSP 侧 compute 被跳过
  - 可以作为 host/queue 开销基线
- `OPMASK=0x3`
  - queue + compute 都打开
  - 对应真实 HTP 算子运行时间

`GGML_HEXAGON_HOSTBUF=0` 是为了让 `MUL_MAT` 使用 HTP repack buffer，和 Snapdragon 文档里的 op test 保持一致。

默认精度覆盖：

| `type_a:type_b` | 说明 |
|-----------------|------|
| `q4_0:f32` | Q4_0 权重，F32 activation |
| `q8_0:f32` | Q8_0 权重，F32 activation |
| `iq4_nl:f32` | IQ4_NL 权重，F32 activation |
| `mxfp4:f32` | MXFP4 权重，F32 activation |
| `f16:f32` | F16 权重，F32 activation；没有量化 repack，但用于对比 HTP 运行时间 |

## 4. pack/repack 计时点

HTP 后端的量化权重在 `set_tensor` 时会从 GGML 原始格式 repack 成 HTP 使用的 `x4x2` 布局。

相关代码：

- `ggml/src/ggml-hexagon/ggml-hexagon.cpp`
- `ggml_backend_hexagon_buffer_set_tensor(...)`
- `repack_q4_0_q4x4x2(...)`
- `repack_q8_0_q8x4x2(...)`
- `repack_mxfp4_mxfp4x4x2(...)`

profile 日志：

```text
ggml-hex: HTP0 profile-pack set-tensor a : type q4_0 dims 14336:4096:1:1 offset 0 size 33030144 usec 70477
```

这个 `usec` 就是 host 侧 pack/repack 这一次 `set_tensor` 的耗时。

## 5. HTP 运行时间

HTP 执行时间使用 `test-backend-ops perf` 的整体平均耗时：

```text
MUL_MAT(...): 10000 runs - 12.34 us/run - ...
```

这里的 `us/run` 是测试框架按多轮 graph compute 聚合出来的平均耗时，适合横向比较不同精度。`OPMASK=0x1` 的 `us/run` 是 queue-only 基线，`OPMASK=0x3` 的 `us/run` 是 queue + HTP compute 的完整运行时间。

## 6. 读日志的方法

优先看 3 类行：

```bash
rg 'profile-pack|runs -' llama-cpp-code-view/results/htp-HTP0-MUL_MAT-*.log
```

建议记录表：

| 项 | 来源 | 含义 |
|----|------|------|
| pack usec | `profile-pack` | host 侧 repack 一次输入 tensor 的耗时 |
| us/run | `test-backend-ops perf` | 框架统计的平均单次 op 时间 |

## 7. 注意事项

- 设备侧需要已经安装带 Hexagon 后端的 `test-backend-ops`
- 默认设备目录是 `/data/local/tmp/llama.cpp`
- 默认 package 分支目录是 `.`
- 如果设备侧安装到了其它位置，用 `BASEDIR=...` 覆盖
- 如果要测多 HTP session，用 `NDEV=2 D=HTP0` 或按当前后端命名调整
- 如果想看更详细 HTP 日志，用 `V=1` 或 `V=2`
- `test-backend-ops perf` 的 `-p` 是正则过滤，默认形状要匹配当前源码里已有的 perf case；如果过滤不到 case，日志只会显示 backend OK，不会有 `runs - ... us/run`

一个完整命令示例：

```bash
H=127.0.0.1 P=40404 \
D=HTP0 \
OP=MUL_MAT \
PRECISIONS='q4_0:f32 q8_0:f32 iq4_nl:f32 mxfp4:f32 f16:f32' \
M=4096 N=1 K=14336 \
OUT=llama-cpp-code-view/results \
./scripts/snapdragon/adb/profile-htp-op.sh
```

## 8. 本地执行记录

本轮最终从头执行的命令是：

```bash
HEXAGON_SDK_ROOT=/root/hexagon \
HEXAGON_TOOLS_ROOT=/root/hexagon/tools/HEXAGON_Tools/19.0.07 \
ANDROID_NDK_ROOT=/root/hexagon/tools/android-ndk-r25c \
PREBUILT_LIB_DIR=android_aarch64 \
H=127.0.0.1 P=40404 \
./scripts/snapdragon/adb/build-push-profile-htp-op.sh
```

本轮环境：

```text
Hexagon SDK: /root/hexagon
Hexagon SDK version: 6.5.0.0
Hexagon Tools: /root/hexagon/tools/HEXAGON_Tools/19.0.07
Android NDK: /root/hexagon/tools/android-ndk-r25c
ADB: 127.0.0.1:40404
```

完整流程日志：

```text
llama-cpp-code-view/results/htp-build-push-test-20260429-055048.log
llama-cpp-code-view/results/htp-build-push-test-20260429-055048.mmd
llama-cpp-code-view/results/htp-HTP0-MUL_MAT-20260429-055301.log
```

本轮结果：

| 精度 | queue pack usec | full pack usec | queue us/run | full us/run |
|------|-----------------|----------------|--------------|-------------|
| `q4_0:f32` | 67493 | 70477 | 1.36 | 570.67 |
| `q8_0:f32` | 34222 | 38858 | 1.36 | 1077.18 |
| `iq4_nl:f32` | 36897 | 38463 | 1.10 | 574.85 |
| `mxfp4:f32` | 54082 | 53881 | 1.10 | 603.31 |
| `f16:f32` | - | - | 1.07 | 2040.90 |

`f16:f32` 没有量化 repack，所以没有 `profile-pack` 行。

## 9. 扩展到 CPU / GPU / NPU 矩阵乘对比

前面的流程解决的是 “怎么单独 profile HTP 的 `MUL_MAT`”。但如果目标变成端侧 LLM 推理里的矩阵乘选型，单看 HTP 还不够，还需要同时把 `CPU`、`GPUOpenCL` 和 `HTP0` 放到同一套 case 里比较。

本轮补了一套并行对比脚本：

- `scripts/snapdragon/adb/build-push-profile-matmul-compare.sh`
- `scripts/snapdragon/adb/profile-matmul-compare.sh`

对应的 `test-backend-ops perf` case 也额外补了三组 LLM 常见 shape：

- `m=<sweep>, n=6144, k=2048`
- `m=<sweep>, n=2048, k=6144`
- `m=<sweep>, n=2048, k=2048`
- `m sweep = 1,2,4,8,16,32,64,128,512`

默认精度先测：

- `q4_0:f32`
- `f16:f32`

这样做的目的很直接：

- `CPU` 给一个通用 baseline
- `GPUOpenCL` 用 `cl_profiling.csv` / `cl_trace.json` 保留 device-kernel 时间
- `HTP0` 继续用 `profile-pack` 保留量化权重 repack 时间，再配合 `OPMASK=0x1` / `0x3` 看 queue-only 和 full run

### 9.1 GPU 侧的关键坑

如果 package 里把 host 侧交叉编译用的 `libOpenCL.so` 一起推到设备，运行时很容易直接把它当成真正的 OpenCL driver 用掉，结果就是：

```text
ggml_opencl: OpenCL profiling enabled
ggml_opencl: platform IDs not available.
```

这时 `GPUOpenCL` 实际上根本没起来，`test-backend-ops` 只会把其它后端列出来然后跳过。

本轮实际验证后，正确做法是：

- 构建时仍然需要 `OpenCL_INCLUDE_DIR` 和 `OpenCL_LIBRARY`
- 但推送到设备的 package 里不要再带 `libOpenCL.so`
- 让设备直接使用 `/vendor/lib64/libOpenCL.so`

设备上把错误打包的 `libOpenCL.so` 移走以后，可以立刻看到真实平台枚举：

```text
ggml_opencl: selected platform: 'QUALCOMM Snapdragon(TM)'
ggml_opencl: device: 'QUALCOMM Adreno(TM) 830 (OpenCL 3.0 Adreno(TM) 830)'
```

### 9.2 HTP 为什么在这些 shape 上全部不支持

这轮最容易误判的点，是把 “HTP 跑不起来” 归因到 OpenCL 包或者脚本问题。实际对照后不是这样。

同一个 OpenCL + Hexagon package 里，旧的已知可跑 case：

- `type_a=q4_0,type_b=f32,m=4096,n=1,k=14336`

仍然可以正常跑通 `HTP0`。但新加的三组对比 shape 会被当前 `ggml-hexagon` 直接拒绝。

原因在 `ggml/src/ggml-hexagon/ggml-hexagon.cpp` 的 `ggml_hexagon_supported_mul_mat(...)`：

```cpp
if (ggml_nrows(src1) > 1024 || src1->ne[2] != 1 || src1->ne[3] != 1) {
    return false;  // no huge batches or broadcasting (for now)
}
```

把 debug 日志打开以后，`m=1,n=6144,k=2048` 这一类 case 的实际张量映射是：

```text
ggml-hex: HTP0 supports-op MUL_MAT : a x b -> out : 2048:1 x 2048:6144 -> 1:6144 : ... : no
```

也就是说这里触发限制的不是 `m`，而是 `src1` 的行数已经对应到 `n=6144`。这和当前实现里的 `ggml_nrows(src1) <= 1024` 约束直接冲突。

因此对本轮目标 shape 可以先得出一个明确结论：

- `n=2048` 和 `n=6144` 这两类输出宽度，在当前 `HTP MUL_MAT` 实现下都不会进入 HTP
- 所以这批 case 可以稳定做 `CPU` / `GPUOpenCL` 对比
- 但 `NPU` 这边当前只能给出 “不支持” 结论，不能继续谈 repack/compute 时间对比

### 9.3 当前最小验证结果

先做了一组最小 sanity check：

| backend | precision | shape `(m,n,k)` | 结果 |
|---------|-----------|-----------------|------|
| `CPU` | `q4_0:f32` | `(1,6144,2048)` | `3379.15 us/run` |
| `GPUOpenCL` | `q4_0:f32` | `(1,6144,2048)` | `3203.53 us/run` |
| `HTP0` | `q4_0:f32` | `(1,6144,2048)` | `not supported` |

GPU 侧同时能拿到：

- `cl_profiling.csv`
- `cl_trace.json`

这两份文件足够继续拆 device kernel 时间。但这里要注意一件事：

- `cl_profiling.csv` 记录的是 OpenCL device event 时间
- `test-backend-ops perf` 的 `us/run` 是框架侧总时间

在当前 Adreno 驱动上，这两个数字不一定能无歧义地直接相减成 “host layout / memory read 时间”。所以更稳妥的做法是：

- 保留 `us/run`
- 保留 `cl_profiling.csv` 的 kernel 统计
- 只在两者自洽时再导出额外的 host-overhead 列

这也是当前脚本的处理方式。

### 9.4 这组脚本现在适合做什么

如果目标是继续补端侧矩阵乘数据，这套脚本现在更适合两类工作：

1. 先完整扫 `CPU` 和 `GPUOpenCL`，把 `m sweep` 跑满，得到 decode 小 batch 到较大 batch 的趋势线。
2. 单独给 `HTP0` 选一组当前实现明确支持的 shape，再继续分析 repack 时间和 full compute 时间。

如果后续想把 `NPU` 也纳入同一张对比表，前提不是改脚本，而是先放宽或重做 `ggml-hexagon` 里 `MUL_MAT` 的 shape 支持条件。

## 10. 构建修正记录

为让 `/root/hexagon` 这套 SDK 直接跑通，本轮脚本做了几处本地自动化修正：

- CMake 配置显式传入 `PREBUILT_LIB_DIR=android_aarch64`
- 如果 `/root/hexagon/ipc/fastrpc/qaic/bin/qaic` 不存在，但 `Ubuntu/qaic` 存在，脚本会自动补 `bin/qaic` 链接
- build step 显式构建 `test-backend-ops` 和 `htp-v68 htp-v69 htp-v73 htp-v75 htp-v79 htp-v81`
- `cmake --install` 只安装库和头文件，随后脚本把 `test-backend-ops` 单独复制到 package 的 `bin/` 目录
- 设备目录先清理后推送：`/data/local/tmp/llama.cpp`

本次最终测试不再使用账号密码，不需要 `qsc-cli` 登录。
