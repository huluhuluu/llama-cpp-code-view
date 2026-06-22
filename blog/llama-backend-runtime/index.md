---
title: "llama.cpp 后端执行"
date: 2026-04-23T00:00:00+00:00
lastmod: 2026-05-21T00:00:00+08:00
draft: true
description: "对照代码梳理 llama.cpp 的设备选择、buffer type、权重放置、scheduler 切图与底层计算执行路径"
slug: "llama-cpp-backend-runtime"
tags: ["llama.cpp", "backend", "ggml"]
categories: ["llama.cpp"]

comments: true
math: true
---

# llama.cpp 后端执行

- [llama.cpp 后端执行](#llamacpp-后端执行)
  - [1. 先分概念](#1-先分概念)
    - [1.1 device](#11-device)
    - [1.2 buffer type](#12-buffer-type)
    - [1.3 backend](#13-backend)
  - [2. 用户参数](#2-用户参数)
  - [3. 选设备](#3-选设备)
    - [3.1 显式设备](#31-显式设备)
    - [3.2 默认发现](#32-默认发现)
    - [3.3 单设备模式](#33-单设备模式)
  - [4. 放权重](#4-放权重)
    - [4.1 buffer 列表](#41-buffer-列表)
    - [4.2 split_mode](#42-splitmode)
    - [4.3 `n_gpu_layers` 和 `tensor_split`](#43-ngpulayers-和-tensorsplit)
    - [4.4 三类层](#44-三类层)
  - [5. 选 buffer type](#5-选-buffer-type)
  - [6. 写入后端内存](#6-写入后端内存)
    - [6.1 mmap](#61-mmap)
    - [6.2 普通分配](#62-普通分配)
    - [6.3 异步上传](#63-异步上传)
  - [7. `llama_context` 里的 backend](#7-llamacontext-里的-backend)
  - [8. scheduler 切图](#8-scheduler-切图)
    - [8.1 初始化](#81-初始化)
    - [8.2 `split_graph()`](#82-split_graph)
    - [8.3 weights buffer](#83-weights-buffer)
  - [9. 真正执行](#9-真正执行)
    - [9.1 split 顺序](#91-split-顺序)
    - [9.2 输入复制](#92-输入复制)
    - [9.3 backend 计算](#93-backend-计算)
    - [9.4 kernel 位置](#94-kernel-位置)
  - [10. pipeline parallel](#10-pipeline-parallel)
  - [11. 分层理解](#11-分层理解)
  - [12. 阅读顺序](#12-阅读顺序)
  - [13. 小结](#13-小结)

> 代码基线：[`ggml-org/llama.cpp@30dce2c`](https://github.com/ggml-org/llama.cpp/tree/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba)

> 说明：本文先把“权重在哪”和“图在哪算”拆清楚，后续再补具体后端分支。

本文对照源码梳理 `llama.cpp` 的后端选择和运行时执行路径，主要看 3 个问题：

1. `llama.cpp` 运行时怎么选择后端？
2. 模型权重怎么放到不同后端上？
3. 真正的底层计算是怎么跑起来的？

先把结论放前面：

- `llama.cpp` 里“后端”分两层：
  - **模型存储后端**：权重放到哪里
  - **计算执行后端**：图上每个 op 在哪里算
- 模型加载时会先选设备、选 buffer type、分配权重
- 推理时会再创建 runtime backend + scheduler，把图切成多个 split，分别派到 CPU/GPU/ACCEL 后端执行

如果只记一句话：

**模型加载决定“权重在哪”；scheduler 决定“这一轮图的哪些节点在哪算”。**

本文按这条后端主线对照代码：

| 阶段 | 对照代码 | 重点 |
|------|----------|------|
| 用户参数 | `include/llama.h`、`common/arg.cpp` | `devices`、`n_gpu_layers`、`split_mode` 等参数从哪里来 |
| 设备选择 | `src/llama.cpp` 的 `llama_model_load_from_file_impl(...)` | 模型加载阶段如何枚举和筛选 backend device |
| 权重放置 | `llama_model::load_tensors(...)` | tensor 如何选择 device / buffer type 并分配 buffer |
| context backend | `src/llama-context.cpp` | `llama_context` 创建时如何准备 runtime backend 和 scheduler |
| 图切分 | `ggml_backend_sched_split_graph(...)` | scheduler 如何按 backend 支持情况切 graph |
| 底层执行 | `ggml_backend_sched_graph_compute_async(...)`、各 backend 的 `graph_compute` | split graph 如何下发到 CPU/CUDA/Metal/Hexagon 等后端 |

---

## 1. 先分清 3 个容易混的概念

### 1.1 device

例如：

- CPU
- CUDA GPU
- Metal GPU
- Vulkan device
- SYCL device
- RPC device
- Meta device

接口在：

- [`ggml/include/ggml-backend.h`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/ggml/include/ggml-backend.h)

### 1.2 buffer type

这不是“设备本身”，而是：

- 这个设备用什么内存类型来放 tensor

例如：

- 默认 device buffer
- host buffer
- split buffer
- backend 提供的 extra buffer

### 1.3 backend

这是运行时执行实体，可以理解成：

- 一个具体可提交 op / graph 的执行流或执行上下文

所以阅读源码时要分开：

- **device 决定物理设备**
- **buffer type 决定 tensor 放置**
- **backend 决定 graph 怎么执行**

---

## 2. 用户层能控制什么

和后端选择相关的参数主要来自：

- [`include/llama.h`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/include/llama.h)
- [`common/common.h`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/common/common.h)
- [`common/arg.cpp`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/common/arg.cpp)

关键参数有：

- `devices`
  - 显式指定设备列表
- `n_gpu_layers`
  - 放到 GPU 的层数
- `split_mode`
  - `none / layer / row / tensor`
- `main_gpu`
  - 单 GPU 模式下选哪个 GPU
- `tensor_split`
  - 多设备分配比例
- `op_offload`
  - 是否允许 op offload
- `offload_kqv`
  - KV/QKV 是否 offload

这几个参数同时影响：

- 模型权重分布
- runtime scheduler 的可选执行路径

---

## 3. 模型加载时怎么选设备

设备选择的主逻辑在：

- [`src/llama.cpp`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src/llama.cpp)
- `llama_model_load_from_file_impl(...)`

### 3.1 用户显式传了 `params.devices`

如果用户直接给了 device 列表：

- `llama.cpp` 就优先用它

特殊情况：

- `LLAMA_SPLIT_MODE_TENSOR`
  - 不直接把多个 device 塞进模型
  - 而是创建一个 **Meta device**

这个 Meta device 本质上是：

- 多个底层设备的聚合包装

### 3.2 默认设备发现

如果用户没显式指定设备，代码会枚举：

- 所有 backend device

然后按类型分组：

- GPU
- IGPU
- RPC servers

其中：

- CPU/ACCEL 在模型设备列表阶段先跳过
- RPC device 会优先放到前面
- IGPU 只有在没有更合适设备时才作为 fallback

还有一个细节：

- 如果两个 GPU `device_id` 相同，会去重

### 3.3 `split_mode == none`

如果是单设备模式：

- 只保留 `main_gpu`
- 或者 `main_gpu < 0` 时清空设备列表，走纯 CPU

所以“是否用 GPU”第一层并不是在 `decode()` 决定，而是在：

- **模型创建阶段**

---

## 4. 模型权重怎么决定放到哪里

这部分核心在：

- [`src/llama-model.cpp`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src/llama-model.cpp)
- `llama_model::load_tensors(...)`

### 4.1 先生成 CPU/GPU buffer type 列表

代码会构造：

- `cpu_buft_list`
- `gpu_buft_list`

其中 GPU 侧可能包含：

- 默认 device buffer
- split buffer
- extra buffer types
- 最后追加 CPU buffer type 作为 fallback

所以一个张量不是只有一个落点，而是：

- **有一组候选 buffer type**

### 4.2 `split_mode` 影响的是什么

#### `LLAMA_SPLIT_MODE_LAYER`

按层分配：

- 不同层的权重分给不同设备

#### `LLAMA_SPLIT_MODE_ROW`

优先尝试设备提供的：

- split buffer type

这更像：

- 单 tensor 内部的行级切分 / 分布式放置

#### `LLAMA_SPLIT_MODE_TENSOR`

通过 Meta device 做更明确的张量并行。

#### `LLAMA_SPLIT_MODE_NONE`

不做多设备切分，尽量单设备。

### 4.3 `n_gpu_layers` 和 `tensor_split`

加载时会计算：

- 哪些 repeating layer 在 CPU
- 哪些在 GPU
- 多 GPU 时每个 layer 更偏向哪张卡

默认如果 `tensor_split` 全是 0：

- 会按各设备可用显存估算比例

这说明：

- `llama.cpp` 的默认多卡分配不是简单平均分
- 而是偏向“按可用显存估算”

### 4.4 input / repeating / output 三类层分开处理

源码里明确区分：

- `dev_input`
- `dev_layer`
- `dev_output`

其中一个重要经验点是：

- input layer 通常固定留在 CPU
- 重复层按 offload 规则分发
- output layer 单独处理

这和很多“全部层平均 offload”的想象不一样。

---

## 5. 具体到单个 tensor，怎么选 buffer type

这是：

- `llama_model_loader::create_tensor(...)`

在做的事。

它会根据：

- tensor 对应的逻辑层类型
- tensor 对应 op 类型
- tensor 数据类型
- 当前层的候选 `buft_list`
- 用户的 `tensor_buft_overrides`

去调用：

- `select_weight_buft(...)`

选出一个兼容 buffer type。

所以模型权重放置不是“整层硬塞 GPU”，而是：

- **每个 tensor 单独做兼容性和优先级选择**

如果某个理想 buffer type 不兼容，还会：

- 退回到别的 buffer type
- 必要时退回 CPU

---

## 6. 权重数据怎么真的进入后端内存

还是在：

- `llama_model::load_tensors(...)`
- `llama_model_loader::load_all_data(...)`

这里主要有三种路径。

### 6.1 mmap + host ptr 映射

如果满足条件：

- 开启 `mmap`
- backend 支持 `buffer_from_host_ptr`
- 当前 buffer type 是默认 device buffer

则会把文件映射区的一段 host memory：

- 直接包装成 backend buffer

这可以减少：

- 一次额外复制

### 6.2 普通 buffer 分配

否则走：

- `ggml_backend_alloc_ctx_tensors_from_buft(...)`

为整个 `ggml_context` 里的 tensor 分配真实 buffer。

### 6.3 非 mmap 时的异步上传

如果：

- tensor 目标不在 host buffer
- backend 支持 async / host buffer / events

则 loader 会：

1. 读文件到 pinned host buffer
2. `ggml_backend_tensor_set_async(...)`
3. 用 event 同步上传

这是一条典型的：

- 文件 -> pinned host -> device buffer

路径。

---

## 7. `llama_context` 创建时，还会再创建哪些 runtime backend

即使模型权重已经分布好了，推理时还会在：

- [`src/llama-context.cpp`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src/llama-context.cpp)

的构造函数里创建真正运行用的 backend。

它会依次创建：

1. 模型设备对应的 GPU/backend
2. 所有 `ACCEL` backend
   - 例如 BLAS 这类加速后端
3. CPU backend

然后构造：

- `backend_ptrs`
- `backend_buft`
- `ggml_backend_sched`

这里有一个很重要的架构边界：

- 模型加载时的 `model.devices`
  - 更偏向“权重放置”
- context 构造时的 `backends`
  - 更偏向“本次推理可调度的执行器”

---

## 8. scheduler 是怎么把图切给不同后端的

核心在：

- [`ggml/src/ggml-backend.cpp`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/ggml/src/ggml-backend.cpp)

主要入口是：

- `ggml_backend_sched_new(...)`
- `ggml_backend_sched_split_graph(...)`
- `ggml_backend_sched_alloc_graph(...)`
- `ggml_backend_sched_graph_compute_async(...)`

### 8.1 scheduler 初始化

`ggml_backend_sched_new(...)` 会拿到：

- backend 列表
- 对应默认 buffer type
- graph size
- 是否 parallel
- 是否 op_offload

然后建立：

- backend 数组
- event
- graph allocator
- split 状态

### 8.2 `split_graph()` 做的事情

它不是简单按层切图，而是多轮启发式分配：

1. 先给已有 buffer/预分配输入的节点分 backend
2. 向前向后扩展 backend 归属
3. 尝试升级到更高优先级 backend
4. 给剩余 src / view 节点补 backend

决定依据包括：

- tensor 当前 buffer 所在 backend
- backend 是否支持这个 op
- backend 是否支持相关 buffer type
- 权重 tensor 是否已经在某个 backend 上

所以：

- **后端调度是图级启发式，不是死板的“这一层一定在某设备算”**

### 8.3 为什么标记 weights buffer 很重要

前面模型加载时会把权重 buffer 标记成：

- `GGML_BACKEND_BUFFER_USAGE_WEIGHTS`

这会帮助 scheduler 更倾向于把使用该权重的 op：

- 放到权重所在 backend 上执行

这样能减少：

- 权重跨设备复制

---

## 9. 真正执行时，底层计算怎么进行

### 9.1 scheduler 先按 split 顺序执行

`ggml_backend_sched_compute_splits(...)` 的主逻辑是：

1. 逐个 split 取出对应 backend
2. 先把输入 tensor 拷到该 split backend
3. 调 backend 的 `graph_compute_async`
4. 用 event 管理跨 backend 同步

也就是说：

- 图不是一次性丢给“神秘黑盒”
- 而是被拆成多个 backend-local subgraph 顺序推进

### 9.2 跨 backend 的输入复制

如果某个 split 的输入来自别的 backend，scheduler 会：

- `ggml_backend_tensor_copy(...)`
- 或 async copy

必要时等待 event。

对于 MoE 权重，还做了一个优化：

- 只复制当前激活到的 expert 子集

这说明底层执行不是“所有权重每轮都完整搬运”。

### 9.3 backend 自己怎么算

当 scheduler 调到某个 backend 时，真正的执行入口是 backend 自己的：

- `graph_compute` / `graph_compute_async`

例如：

- CPU:
  - [`ggml/src/ggml-cpu/ggml-cpu.cpp`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/ggml/src/ggml-cpu/ggml-cpu.cpp)
- Metal:
  - [`ggml/src/ggml-metal/ggml-metal.cpp`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/ggml/src/ggml-metal/ggml-metal.cpp)
- SYCL:
  - [`ggml/src/ggml-sycl/ggml-sycl.cpp`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/ggml/src/ggml-sycl/ggml-sycl.cpp)
- BLAS:
  - [`ggml/src/ggml-blas/ggml-blas.cpp`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/ggml/src/ggml-blas/ggml-blas.cpp)

这些 backend 最终会各自实现：

- graph 级执行
- tensor copy
- event 同步
- op 支持判断

### 9.4 kernel 在哪里

再往下看，真正的算子 kernel 分布在各 backend 目录里。

例如 CPU 侧大量算子都在：

- [`ggml/src/ggml-cpu/ops.cpp`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/ggml/src/ggml-cpu/ops.cpp)

里面能直接看到：

- `ggml_compute_forward_mul_mat`
- `ggml_compute_forward_get_rows`
- `ggml_compute_forward_rope`
- `ggml_compute_forward_flash_attn_ext`

这意味着：

- 上层图是统一的 ggml graph
- 底层具体 kernel 是各 backend 自己实现

---

## 10. pipeline parallel / async 是怎么接进来的

在 `llama_context` 构造时，会判断：

- 是否多设备
- 是否 full offload
- `split_mode` 是否合适
- backend 是否支持 `async + events`

满足时会开启：

- `pipeline_parallel`

这会让 scheduler 可以使用：

- 多份 copy
- event 链
- 更强的异步流水

但它不是默认无条件开启的，因为：

- 会增加内存占用

---

## 11. 一个非常重要的分层理解

很多人会问：

- “我用了 CUDA，是不是所有东西都在 CUDA 上算？”

答案通常不是。

在 `llama.cpp` 里常见的是：

- 一部分权重在 GPU
- 一部分小张量在 CPU/host
- 一部分 op 由 ACCEL backend 接手
- scheduler 负责跨 backend 复制和同步

所以真实执行往往是：

- **多 backend 协作**

而不是：

- **单 backend 全包**

---

## 12. 阅读这条线最推荐的源码顺序

建议顺序：

1. [`ggml/include/ggml-backend.h`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/ggml/include/ggml-backend.h)
2. [`src/llama.cpp`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src/llama.cpp) 里 `llama_model_load_from_file_impl`
3. [`src/llama-model.cpp`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src/llama-model.cpp) 里 `load_tensors`
4. [`src/llama-context.cpp`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src/llama-context.cpp) 构造函数
5. [`ggml/src/ggml-backend.cpp`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/ggml/src/ggml-backend.cpp)
6. 你当前机器对应的 backend 实现目录

如果你是：

- CUDA 用户：优先读 `ggml-cuda`
- Apple 端：优先读 `ggml-metal`
- 纯 CPU：优先读 `ggml-cpu`

---

## 13. 最终结论

### 13.1 后端怎么选择

先在模型加载阶段根据：

- `devices`
- `split_mode`
- `main_gpu`
- `n_gpu_layers`
- `tensor_split`

决定模型设备和权重放置。

### 13.2 权重怎么加载到后端

按 tensor 粒度选择 buffer type，再通过：

- mmap
- 普通 buffer 分配
- async upload

进入 backend buffer。

### 13.3 底层计算怎么进行

推理时由：

- `ggml_backend_sched`

把 ggml graph 切成多个 split，执行时：

1. 准备 split 输入
2. 必要时跨 backend 拷贝
3. 调 backend 的 `graph_compute_async`
4. 用 event 同步

### 13.4 最应该抓住的一句话

**在 `llama.cpp` 里，后端不是一个“全局开关”，而是一套“设备选择 + 张量放置 + 图切分 + kernel 执行”的分层机制。**
