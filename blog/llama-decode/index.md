---
title: "llama.cpp decode 主流程"
date: 2026-04-23T00:00:00+00:00
lastmod: 2026-05-21T00:00:00+08:00
draft: true
description: "对照代码梳理 llama_decode() 内部的 batch 规范化、memory 准备、ubatch 拆分、构图执行与输出回收"
slug: "llama-cpp-decode"
tags: ["llama.cpp", "decode", "runtime"]
categories: ["llama.cpp"]

comments: true
math: true
---

# llama.cpp 的 `llama_decode()` 主流程

- [llama.cpp 的 `llama_decode()` 主流程](#llamacpp-的-llama_decode-主流程)
  - [1. 先看语义](#1-先看语义)
  - [2. 入口在哪](#2-入口在哪)
  - [3. 先规范 batch](#3-先规范-batch)
    - [3.1 没 memory 先转 `encode()`](#31-没-memory-先转-encode)
    - [3.2 `llama_batch_allocr::init()`](#32-llama_batch_allocrinit)
    - [3.3 先算规模](#33-先算规模)
  - [4. 再准备 memory](#4-再准备-memory)
    - [4.1 先清理挂起更新](#41-先清理挂起更新)
    - [4.2 `memory->init_batch(...)`](#42-memory-init_batch)
    - [4.3 失败分支](#43-失败分支)
  - [5. 预留输出](#5-预留输出)
  - [6. 按 `ubatch` 执行](#6-按-ubatch-执行)
    - [6.1 为什么要拆](#61-为什么要拆)
    - [6.2 每轮输出多少](#62-每轮输出多少)
  - [7. `process_ubatch()`](#7-process_ubatch)
  - [8. 应用 memory](#8-应用-memory)
  - [9. 图可复用](#9-图可复用)
    - [9.1 复用旧图](#91-复用旧图)
    - [9.2 重建新图](#92-重建新图)
  - [10. 写入输入](#10-写入输入)
  - [11. 交给 scheduler](#11-交给-scheduler)
  - [12. 回收输出](#12-回收输出)
    - [12.1 logits](#121-logits)
    - [12.2 embeddings](#122-embeddings)
    - [12.3 backend sampling](#123-backend-sampling)
  - [13. 映射回 batch](#13-映射回-batch)
  - [14. 出错清理](#14-出错清理)
  - [15. 流程图](#15-流程图)
  - [16. 设计原因](#16-设计原因)
  - [17. 阅读顺序](#17-阅读顺序)
  - [18. 小结](#18-小结)

> 代码基线：[`ggml-org/llama.cpp@30dce2c`](https://github.com/ggml-org/llama.cpp/tree/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba)

> 说明：本文先串起 `llama_decode()` 的主流程，后续会继续展开 `process_ubatch()` 和 scheduler 细节。

本文对照源码梳理一次 `llama_decode(ctx, batch)` 调用在 runtime 里的完整主流程，重点看 `llama_batch_allocr`、`memory->init_batch()`、`process_ubatch()` 和 `graph_compute()`。

先把结论放前面：

- `llama_decode()` 不是“直接跑一遍模型”这么简单
- 它内部会依次做：
  - batch 规范化
  - memory/KV 准备
  - 逻辑 batch 到 `ubatch` 的拆分
  - 图构建或图复用
  - scheduler 异步执行
  - logits / embeddings / backend sampling 输出回收

一句话概括：

**`llama_decode()` 先把输入整理成可执行的 memory 计划，再按 `ubatch` 逐轮构图执行，并把输出映射回用户 batch。**

本文按这条 runtime 主线对照代码：

| 阶段 | 对照代码 | 重点 |
|------|----------|------|
| API 入口 | `include/llama.h`、`src/llama-context.cpp` 的 `llama_context::decode()` | `llama_decode(ctx, batch)` 真正进入哪里 |
| batch 规范化 | `src/llama-batch.cpp` 的 `llama_batch_allocr::init()` | `pos`、`seq_id`、`logits` 怎么补齐和校验 |
| memory 准备 | `memory_update(...)`、`memory->init_batch(...)` | 本轮 decode 如何申请 KV/recurrent 写入计划 |
| 物理执行单元 | `llama_ubatch`、`process_ubatch(...)` | 逻辑 batch 怎么拆成多次 graph execution |
| 构图与执行 | `llama_model::build_graph(...)`、`llama_context::graph_compute(...)` | 图如何复用、重建、交给 scheduler 执行 |
| 输出回收 | `t_logits`、`t_embd`、backend sampling 输出 | backend 结果如何映射回用户 batch 顺序 |

---

## 1. API 语义先看清

接口定义在：

- [`include/llama.h`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/include/llama.h)

文档里给出的返回语义很重要：

- `0`: success
- `1`: 找不到 KV slot
- `2`: aborted
- `-1`: 输入 batch 非法
- `< -1`: 更严重的错误

这里已经说明一个事实：

`llama_decode()` 不只是算子执行接口，它还负责：

- 操作 memory/KV
- 管理 batch 生命周期
- 在失败时回滚或部分回滚状态

---

## 2. 入口在 `llama_context::decode()`

核心实现位于：

- [`src/llama-context.cpp`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src/llama-context.cpp)

真正干活的是：

- `llama_context::decode(const llama_batch & batch_inp)`

它的主流程可以抽成 8 步：

1. 校验输入 batch
2. 用 `llama_batch_allocr` 规范化 batch
3. 更新 memory，并创建 batch 对应的 memory context
4. 按 `n_ubatch` 逐个取出 `ubatch`
5. 对每个 `ubatch` 做 `process_ubatch()`
6. 从 backend 异步拷回 logits / embeddings / sampler 结果
7. 把输出重新映射到用户 batch 顺序
8. 返回状态码

---

## 3. 第一阶段：输入 batch 规范化

### 3.1 没有 memory 时会转去 `encode()`

如果当前 context 没有 decoder memory：

- `decode()` 会直接转去 `encode()`

这主要用于：

- encoder-only 或 enc-dec 的 encoder 路径

### 3.2 `llama_batch_allocr::init()`

真正的 batch 预处理是：

- `balloc->init(batch_inp, vocab, memory.get(), n_embd, n_seq_max, output_all)`

这一步会完成：

- token / embd 输入合法性检查
- `pos` 规范化
- `seq_id` 规范化
- `logits` 输出位规范化
- 输出 token 计数

这也是为什么我前一份 `batching.md` 里强调：

- `llama_batch` 是一个带 sequence 语义的事务

不是简单的 token 数组。

### 3.3 先得到整个逻辑 batch 的规模

初始化后会拿到：

- `n_tokens_all`
- `n_outputs_all`

然后做几个关键检查：

- pooled embedding 模式必须所有 token 都输出
- `n_tokens_all <= n_batch`
- 非 causal 模式要求 `n_ubatch >= n_tokens_all`

---

## 4. 第二阶段：准备 KV / memory context

这部分是 `decode()` 和“纯前向”最大的区别。

### 4.1 先处理 pending memory 更新

在真正处理 batch 前，会先做：

- `memory_update(false)`

意思是：

- 把之前挂起的 copy / shift / compact 等 memory 操作先落地

### 4.2 `memory->init_batch(...)`

然后进入：

- `memory->init_batch(*balloc, cparams.n_ubatch, output_all)`

返回的是：

- `llama_memory_context_ptr mctx`

这个对象很关键，它同时决定：

- 当前 batch 如何写入 KV / recurrent state
- 当前 batch 会被拆成哪些 `ubatch`

所以 `mctx` 不是“单纯 KV 指针”，它更像：

- **本次 decode 的运行计划**

### 4.3 这里可能失败

`mctx->get_status()` 可能返回：

- `SUCCESS`
- `FAILED_PREPARE`
- `FAILED_COMPUTE`

其中 `FAILED_PREPARE` 往往意味着：

- 找不到合适的 KV slot

这时 `decode()` 会尝试：

- `memory_update(true)` 做一次 cache 优化
- 再重试

如果还是不行，就返回：

- `1`

这就是 `llama_decode()` 返回 `1` 的来源。

---

## 5. 第三阶段：输出 buffer 预留

在真正跑 `ubatch` 前，会先做：

- `output_reserve(n_outputs_all)`

对应实现也在：

- [`src/llama-context.cpp`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src/llama-context.cpp)

这里会准备：

- logits 输出区
- embeddings 输出区
- backend sampler 输出区

这个 buffer 有几个特点：

- 放在 `buf_output`
- 默认偏向 CPU/host buffer
- 如果输出张量所在设备支持 host buffer，会优先选那个设备的 host buffer

所以输出回收不是每次临时 `malloc`，而是：

- context 内部维护的可扩展输出缓冲区

---

## 6. 第四阶段：按 `ubatch` 逐轮执行

真正的主循环是：

- `do { ... } while (mctx->next());`

也就是：

- 一个逻辑 batch
- 会被切成多个物理 `ubatch`
- 每个 `ubatch` 单独构图 / 执行 / 拿输出

### 6.1 为什么要拆成 `ubatch`

原因有两个：

1. `n_batch` 是逻辑输入上限
2. `n_ubatch` 是底层实际计算粒度

所以 `decode()` 的真实执行单位是：

- `llama_ubatch`

不是外部传入的 `llama_batch`

### 6.2 每个 `ubatch` 先算自己有多少输出

进入 `ubatch` 后，先统计：

- `n_outputs_new`

这个值会影响：

- 图里是否需要 `out_ids`
- logits/embd 的输出 shape
- backend sampling 的输出 shape

---

## 7. 第五阶段：`process_ubatch()` 才是核心执行路径

这是 `decode()` 里最值得精读的函数。

它做 5 件事：

1. `mctx->apply()`
2. 决定图是否能复用
3. 如果不能复用就 `model.build_graph(...)`
4. `res->set_inputs(&ubatch)`
5. `graph_compute(...)`

---

## 8. `mctx->apply()`：把这轮 memory 变更真正应用

在构图前，先：

- `mctx->apply()`

它的意义是：

- 让本轮 `ubatch` 对应的 KV / recurrent state 布局正式生效

所以构图时看到的 memory 状态，已经是：

- “这个 `ubatch` 将要使用的那份状态”

---

## 9. 图不是固定的，而是“可复用地动态生成”

### 9.1 先试图复用旧图

`process_ubatch()` 会先构造：

- `graph_params(res, ubatch, mctx, gtype)`

然后检查：

- `res->can_reuse(gparams)`

如果图形状、输入形态、memory 条件没变：

- 就直接复用上一轮 graph

这对生成阶段非常重要，因为：

- 大部分 step 都是 1 token decode
- 图结构高度相似

### 9.2 不能复用时才重新构图

如果不能复用，就会：

1. `ggml_backend_sched_reset(...)`
2. `model.build_graph(gparams)`
3. `ggml_backend_sched_alloc_graph(...)`

也就是说，运行时图来自：

- [`src/llama-model.cpp`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src/llama-model.cpp) 的 `build_graph(...)`

再由它按 `arch` 分发到：

- [`src/models/*.cpp`](https://github.com/ggml-org/llama.cpp/tree/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src)

例如 LLaMA 架构在：

- [`src/models/llama.cpp`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src/models/llama.cpp)

你会看到它是直接按层拼：

- embedding
- norm
- qkv
- rope
- attention
- ffn
- lm_head

最后：

- `ggml_build_forward_expand(gf, cur)`

所以 `llama.cpp` 的推理图是：

- **运行时按 C++ 代码构建的 ggml graph**

不是从模型文件里反序列化出来的。

---

## 10. `res->set_inputs(&ubatch)`：把本轮输入真正喂进图

图分配完之后，才会把本轮 `ubatch` 的数据写入 graph input tensors。

这些输入包括：

- token / embd
- pos
- attention mask
- out_ids
- pooling 相关输入
- recurrent state 辅助输入
- cross attention 输入

这些对象大多定义在：

- [`src/llama-graph.h`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src/llama-graph.h)

例如：

- `llm_graph_input_embd`
- `llm_graph_input_pos`
- `llm_graph_input_out_ids`
- `llm_graph_input_rs`

所以构图和喂数是分开的：

- 先建拓扑
- 再写这轮实际输入

---

## 11. `graph_compute()`：把图交给 scheduler 异步执行

最后执行是：

- `graph_compute(res->get_gf(), ubatch.n_tokens > 1)`

它内部主要做两件事：

1. 根据是否 batched 选择 `n_threads` / `n_threads_batch`
2. 调 `ggml_backend_sched_graph_compute_async(sched, gf)`

这里能看到 `llama.cpp` 的执行分层：

- `llama_context` 负责推理语义
- `ggml_backend_sched` 负责多后端切图和执行
- backend 自己负责 kernel

---

## 12. 第六阶段：从 backend 异步回收输出

一个 `ubatch` 执行完，不会立刻把所有东西同步拉回 CPU，而是按需要：

- `ggml_backend_tensor_get_async(...)`

去拿：

- logits
- embeddings
- pooled embeddings
- backend sampler 结果

### 12.1 logits

如果当前 `ubatch` 需要原始 logits：

- 从 `t_logits` 异步复制到 `logits.data`

### 12.2 embeddings

如果是 embedding 模式，则从：

- `t_embd`

复制到：

- token embedding 输出区
- 或 `embd_seq[seq_id]`

### 12.3 backend sampling

如果配置了 backend samplers，还会拷：

- sampled token
- sampled probs
- sampled logits
- candidate ids

---

## 13. 第七阶段：把输出顺序映射回用户 batch

这一步很容易被忽略，但很关键。

内部 `ubatch` 的输出顺序，不一定和用户传入 `llama_batch` 的顺序一样。

所以 `decode()` 结尾会维护：

- `output_ids`
- `output_swaps`

如果发现输出顺序被重排过：

- 会记录 swap
- 在用户读取 logits / embeddings 时懒执行重排

这也是为什么：

- `llama_get_logits_ith(i)`
- `llama_get_embeddings_ith(i)`

还能按用户视角工作。

---

## 14. 出错时为什么还要清理 memory

如果某个 `ubatch` 失败，`decode()` 不会简单返回。

它还会：

1. 找出这个 `ubatch` 每个 `seq_id` 的最小 position
2. 对这些 sequence 做：
   - `memory->seq_rm(seq_id, pos_min, -1)`

意思是：

- 把本轮失败 `ubatch` 已经写进去的 memory 状态清掉

所以 `decode()` 的错误处理是：

- **尽量把 context 留在一个可继续使用的状态**

但注意：

- aborted / fatal error 情况下，不一定能完全像没执行过一样

这点 `include/llama.h` 的注释已经说明。

---

## 15. 把整条链压缩成一张脑图

一次 `llama_decode()` 可以这样记：

1. 用户给一个 `llama_batch`
2. `balloc` 把它规范化
3. memory/KV 层把它变成一个或多个 `ubatch`
4. 每个 `ubatch`：
   - 应用 memory 变更
   - 构图或复用图
   - 写输入
   - 调度执行
   - 回收输出
5. 最后把输出重新映射回用户 batch 顺序

---

## 16. 为什么这套设计适合端侧

`llama.cpp` 没把推理写成“固定 one-shot 图执行”，而是拆成：

- `model`
- `context`
- `memory`
- `batch`
- `ubatch`
- `graph builder`
- `backend scheduler`

这样做的好处是：

- 容易支持不同模型架构
- 容易支持 KV cache / recurrent state
- 容易支持 batch / micro-batch
- 容易在 CPU / CUDA / Metal / Vulkan / SYCL 间复用同一套上层语义

代价是：

- 代码分层很多
- 第一次阅读会感觉跳转多

---

## 17. 推荐源码阅读顺序

如果你只想把 `decode` 看懂，建议按这个顺序：

1. [`include/llama.h`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/include/llama.h) 里的 `llama_decode`
2. [`src/llama-context.cpp`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src/llama-context.cpp) 的 `llama_context::decode`
3. [`src/llama-batch.h`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src/llama-batch.h)
4. [`src/llama-memory*.cpp`](https://github.com/ggml-org/llama.cpp/tree/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src)
5. [`src/llama-model.cpp`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src/llama-model.cpp) 的 `build_graph`
6. [`src/models/llama.cpp`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src/models/llama.cpp)
7. [`ggml/src/ggml-backend.cpp`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/ggml/src/ggml-backend.cpp)

---

## 18. 最终结论

### 18.1 `llama_decode()` 是什么

它不是一个简单的“跑模型”函数，而是：

- 一个带 memory/KV 语义的批推理执行器

### 18.2 真正的执行单位是什么

是：

- `llama_ubatch`

不是用户传入的整个 `llama_batch`

### 18.3 图从哪里来

图来自：

- `model.build_graph(...)`

按架构动态生成，并可在相邻 step 间复用。

### 18.4 底层执行怎么做

图最终交给：

- `ggml_backend_sched_graph_compute_async(...)`

再由 scheduler 切图并交给具体 backend 执行。

这也是理解 `llama.cpp` 推理主线时最重要的边界。
