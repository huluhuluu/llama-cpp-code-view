---
title: "llama.cpp batching"
date: 2026-04-23T00:00:00+00:00
lastmod: 2026-05-21T00:00:00+08:00
draft: true
description: "对照代码梳理 llama_batch、llama_ubatch 与 llama-server continuous batching 在代码里的衔接关系"
slug: "llama-cpp-batching"
tags: ["llama.cpp", "batching", "server"]
categories: ["llama.cpp"]

comments: true
math: true
---

# llama.cpp batching

- [llama.cpp batching](#llamacpp-batching)
  - [1. 先看入口](#1-先看入口)
  - [2. `llama_batch`](#2-llamabatch)
  - [3. `llama_batch_allocr`](#3-llamabatchallocr)
    - [3.1 补字段](#31-补字段)
    - [3.2 做检查](#32-做检查)
  - [4. `llama_ubatch`](#4-llamaubatch)
  - [5. 怎么切 `ubatch`](#5-怎么切-ubatch)
    - [5.1 `split_simple()`](#51-split_simple)
    - [5.2 `split_equal()`](#52-split_equal)
    - [5.3 `split_seq()`](#53-split_seq)
  - [6. memory 选切法](#6-memory-选切法)
    - [6.1 KV cache](#61-kv-cache)
    - [6.2 recurrent](#62-recurrent)
    - [6.3 hybrid](#63-hybrid)
  - [7. `memory->init_batch()`](#7-memoryinit_batch)
  - [8. `ubatch` 执行](#8-ubatch-执行)
  - [9. continuous batching](#9-continuous-batching)
    - [9.1 decode token](#91-decode-token)
    - [9.2 prompt token](#92-prompt-token)
  - [10. 一个例子](#10-一个例子)
    - [10.1 `split_simple(4)`](#101-split_simple4)
    - [10.2 `split_equal(4)`](#102-split_equal4)
    - [10.3 说明什么](#103-说明什么)
  - [11. 容易混淆的点](#11-容易混淆的点)
    - [11.1 continuous batching](#111-continuous-batching)
    - [11.2 `ubatch` 不是单 token](#112-ubatch-不是单-token)
    - [11.3 不是二维矩阵](#113-不是二维矩阵)
    - [11.4 `n_batch` 和 `n_ubatch`](#114-n_batch-和-n_ubatch)
  - [12. 小结](#12-小结)

> 代码基线：[`ggml-org/llama.cpp@30dce2c`](https://github.com/ggml-org/llama.cpp/tree/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba)

> 说明：本文以 `llama_decode()` 的 batch 拆分逻辑为主，后面会继续补服务端调度链路。

本文对照源码梳理 `llama.cpp` 里 batching 相关代码，重点看 `llama_batch`、`llama_batch_allocr`、`llama_ubatch` 和 `memory->init_batch()` 的衔接关系。

本文按这条 batching 主线对照代码：

| 阶段 | 对照代码 | 重点 |
|------|----------|------|
| 外部输入 | `include/llama.h` 的 `llama_batch` | 为什么 batch 是 token 行表，而不是规则二维矩阵 |
| 规范化 | `src/llama-batch.cpp` 的 `llama_batch_allocr::init()` | 缺省 `pos`、`seq_id`、`logits` 如何补齐 |
| 切分策略 | `split_simple()`、`split_equal()`、`split_seq()` | 逻辑 batch 如何变成 `llama_ubatch` |
| memory 决策 | `llama_kv_cache::init_batch()`、`llama_memory_recurrent::init_batch()`、`llama_memory_hybrid::init_batch()` | 不同 memory 为什么选择不同切法 |
| 图执行 | `llama_context::process_ubatch()` | `ubatch` 如何成为一次 graph execution 的输入 |
| 服务端调度 | `tools/server/server-context.cpp` 的 `update_slots()` | continuous batching 如何在 server 层组装 libllama batch |

---

## 1. 先看入口：`llama_decode()`

对 decoder 路径，入口是：

- [`../src/llama-context.cpp`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src/llama-context.cpp) 的 `llama_context::decode()`

主流程只有四步：

1. `balloc->init(batch_inp, vocab, memory.get(), n_embd, n_seq_max, output_all)`
2. `mctx = memory->init_batch(*balloc, cparams.n_ubatch, output_all)`
3. `do { const auto & ubatch = mctx->get_ubatch(); process_ubatch(...); } while (mctx->next());`
4. 从图结果里提取 logits / embedding / backend sampling 结果

这意味着：

- `llama_batch` 是一次 `llama_decode()` 的逻辑输入
- `llama_ubatch` 是一次图执行的物理输入
- 一个 `llama_batch` 可以被拆成多个 `llama_ubatch`

---

## 2. `llama_batch` 到底是什么

对外 API 的逻辑输入类型是：

- [`../include/llama.h`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/include/llama.h) 的 `llama_batch`

它本质上不是二维张量，而是一组并排数组：

- `token[n_tokens]` 或 `embd[...]`
- `pos[n_tokens]`
- `n_seq_id[n_tokens]`
- `seq_id[n_tokens][...]`
- `logits[n_tokens]`

也就是说：

- 每一行是一个 token
- 每个 token 自己带 `pos` 和 `seq_id`

`llama.cpp` 的 decode 输入更接近“token 行表”，不是 `[batch, seq_len]` 规则矩阵。

---

## 3. `llama_batch_allocr` 实际做什么

对应代码：

- [`../src/llama-batch.h`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src/llama-batch.h)
- [`../src/llama-batch.cpp`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src/llama-batch.cpp)

`llama_batch_allocr::init()` 做两类事情。

### 3.1 补齐缺失字段

如果上层没有把字段填全，`init()` 会补：

- `n_seq_id`
  - 没传时默认为 `1`
- `seq_id`
  - 没传时默认为 sequence `0`
- `pos`
  - 没传时，对每个 sequence 从 `memory->seq_pos_max(seq) + 1` 续上
  - 如果没有 memory，就从 `0` 开始
- `logits`
  - 没传时，默认只输出最后一个 token
  - embedding 模式下会强制所有 token 都输出

### 3.2 做一致性检查

`init()` 还会拒绝非法 batch，主要检查：

- sequence 位置必须接在 memory 末尾后面
- batch 内同一 sequence 的位置不能断裂
- coupled sequence 不能非法分叉
- position 不能倒退

这部分是 decode 能正常写 KV / recurrent state 的前提。

---

## 4. `llama_ubatch` 是什么

定义在：

- [`../src/llama-batch.h`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src/llama-batch.h)

关键字段：

- `n_tokens`
  - 当前 `ubatch` 的 token 总数
- `n_seq_tokens`
  - 每个 sequence set 的 token 数
- `n_seqs`
  - sequence set 个数
- `n_seqs_unq`
  - 唯一 sequence id 个数
- `token / pos / seq_id / output`
  - 当前 `ubatch` 的真实输入数据
- `b_equal_seqs`
  - 这个 `ubatch` 是否由等长 sequence block 组成

最重要的一点：

- `llama_ubatch` 不是“请求”
- `llama_ubatch` 也不是“单 token”
- 它是一次 graph execution 的输入单元

---

## 5. `llama_batch_allocr` 怎么切 `ubatch`

`llama_batch_allocr` 提供 3 种切法。

### 5.1 `split_simple(n_ubatch)`

代码：

- [`../src/llama-batch.cpp`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src/llama-batch.cpp)

行为：

- 找到第一个还没用过的 batch index
- 按原始 batch 顺序一直拿 token
- 拿到 `n_ubatch` 个或者拿完为止

它不要求：

- sequence 等长
- sequence 成组

它就是按 token 行顺序切 micro-batch。

### 5.2 `split_equal(n_ubatch, sequential)`

代码：

- [`../src/llama-batch.cpp`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src/llama-batch.cpp)

行为：

1. 先挑出一组不重叠的 sequence set
2. 然后每轮从每个 sequence set 各拿 1 个 token
3. 只有当所有参与的 sequence set 都还能再拿 1 个 token 时，才继续扩展当前 `ubatch`
4. 最后把各 sequence set 的 token 列表拼接起来

这意味着：

- 同一个 `ubatch` 里的 block 是局部等长的
- 不等长 sequence 不会 padding 到同一块里
- 短 sequence 用完就退出
- 长 sequence 的尾巴留到后续 `ubatch`

注意 token 顺序：

- `split_equal()` 最终是“按 sequence set 拼接”
- 不是 round-robin 交织写回

例如两个 sequence 各取 2 个 token，最终顺序是：

- `[S0[0], S0[1], S1[0], S1[1]]`

不是：

- `[S0[0], S1[0], S0[1], S1[1]]`

### 5.3 `split_seq(n_ubatch)`

代码：

- [`../src/llama-batch.cpp`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src/llama-batch.cpp)

行为：

- 当前 `ubatch` 只保留一个 sequence set
- 继续向后拿 token 时，要求新 token 的 sequence set 是当前 set 的子集

它用于 embedding 等更适合“按序列单独处理”的情况。

---

## 6. 不同 memory 类型怎么选切分策略

真正决定用哪种切法的，不是 server，而是具体 memory 实现。

### 6.1 普通 KV cache

代码：

- [`../src/llama-kv-cache.cpp`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src/llama-kv-cache.cpp) 的 `llama_kv_cache::init_batch()`

规则：

- `n_stream == 1`
  - 用 `split_simple(n_ubatch)`
- `n_stream > 1`
  - 用 `split_equal(n_ubatch, true)`

### 6.2 recurrent memory

代码：

- [`../src/llama-memory-recurrent.cpp`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src/llama-memory-recurrent.cpp) 的 `llama_memory_recurrent::init_batch()`

规则：

- `embd_all == true`
  - 用 `split_seq(n_ubatch)`
- 否则
  - 用 `split_equal(n_ubatch, true)`

并且 `find_slot()` 明确要求：

- `GGML_ASSERT(ubatch.equal_seqs());`

原因很直接：

- recurrent cell 存的是“整个 sequence 的状态”
- 不能处理每条 sequence 新增 token 数不一致的 `ubatch`

### 6.3 hybrid memory

代码：

- [`../src/llama-memory-hybrid.cpp`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src/llama-memory-hybrid.cpp) 的 `llama_memory_hybrid::init_batch()`

规则：

- `embd_all == true`
  - 用 `split_seq(n_ubatch)`
- 否则
  - 如果 attention cache 是 unified
    - 用 `split_equal(n_ubatch, false)`
  - 否则
    - 用 `split_equal(n_ubatch, true)`

然后：

1. 先 `mem_recr->prepare(ubatches)`
2. 再 `mem_attn->prepare(ubatches)`

也就是说 hybrid 先满足 recurrent 侧的约束，再满足 attention 侧的约束。

---

## 7. `memory->init_batch()` 真正在做什么

无论是哪种 memory，实现都一样：

1. `balloc.split_reset()`
2. 循环切出整组 `ubatches`
3. 尝试为每个 `ubatch` 预分配 slot
4. 成功后返回一个 `mctx`
5. 后续 `decode()` 用 `mctx->get_ubatch()` / `mctx->next()` 逐个执行

以普通 KV cache 为例：

- `prepare(ubatches)` 会逐个 `find_slot(ubatch, false)`
- 成功后暂存 slot 信息
- 中途失败就整体失败

所以 `llama_decode()` 返回 `1` 的典型原因不是算子失败，而是：

- 这次 batch 切出来的某个 `ubatch` 找不到可用 KV slot

---

## 8. `ubatch` 到底怎么执行

执行入口是：

- [`../src/llama-context.cpp`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src/llama-context.cpp) 的 `process_ubatch()`

流程很短：

1. `mctx->apply()`
2. 计算 `graph_params`
3. 复用旧图或重新 `build_graph(...)`
4. `res->set_inputs(&ubatch)`
5. `graph_compute(res->get_gf(), ubatch.n_tokens > 1)`

这里要抓住两个事实：

- `set_inputs(&ubatch)` 是把**整个 `ubatch`** 写进输入 tensor
- `graph_compute(...)` 是对**整张图**求值一次

所以它不是：

- `for token in ubatch: 单独跑前向`

而是：

- `for ubatch in ubatches: 跑一次 batched graph`

`graph_compute()` 还会根据 `ubatch.n_tokens > 1` 切换：

- `n_threads_batch` / `threadpool_batch`
- 或 `n_threads` / `threadpool`

所以源码层面对“单 token eval”和“batched eval”本来就是分开的。

---

## 9. `llama-server` 的 continuous batching 到底做了什么

continuous batching 不在 `libllama` 调度层，而在：

- [`../tools/server/server-context.cpp`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/tools/server/server-context.cpp) 的 `update_slots()`

server 每轮按固定顺序组一个 flat `llama_batch`：

### 9.1 先放 decode token

对正在生成的 slot：

- `common_batch_add(batch, slot.sampled, slot.prompt.tokens.pos_next(), { slot.id }, true);`

也就是说：

- 每个 decode slot 往 batch 里塞 1 个 token
- `logits = true`

### 9.2 再放 prompt token

如果 `cont_batching` 开启，或者当前 batch 还空着，就继续扫 prompt：

- `while (slot.prompt.n_tokens() < slot.task->n_tokens() && batch.n_tokens < n_batch) { ... }`

这一层每次也是往同一个 `llama_batch` 里加 token 行：

- `token = cur_tok`
- `pos = slot.prompt.tokens.pos_next()`
- `seq_id = { slot.id }`

server 没有构造二维张量，它只是在同一个 flat batch 里混合：

- decode token
- prefill token

---

## 10. 一个对代码负责的具体例子

这里直接用你关心的场景：

- 2 个 decode 任务：`D0`、`D1`
- 2 个 prefill 任务：`P0` 长度 `52`，`P1` 长度 `79`
- `n_ubatch = 4`

还需要一个前提：

- `n_ubatch` 只决定 micro-batch 大小
- 这一轮 `llama_decode()` 里到底装多少 token，还受 `n_batch` 和 server 遍历顺序影响

下面先固定假设：

- 这一轮 server 已经把这 133 个 token 都塞进当前 `llama_batch`
- `n_batch >= 133`
- slot 遍历顺序是 `D0 -> D1 -> P0 -> P1`

于是当前 flat `llama_batch` 可以写成：

- row `0`：`D0`
- row `1`：`D1`
- row `2..53`：`P0[0..51]`
- row `54..132`：`P1[0..78]`

### 10.1 如果当前 memory 路径用 `split_simple(4)`

这发生在：

- 普通 KV cache
- `n_stream == 1`

那切出来的 `ubatch` 就是沿着 batch 行顺序切：

- `U0 = [D0, D1, P0[0], P0[1]]`
- `U1 = [P0[2], P0[3], P0[4], P0[5]]`
- ...
- `U12 = [P0[46], P0[47], P0[48], P0[49]]`
- `U13 = [P0[50], P0[51], P1[0], P1[1]]`
- `U14 = [P1[2], P1[3], P1[4], P1[5]]`
- ...
- `U32 = [P1[74], P1[75], P1[76], P1[77]]`
- `U33 = [P1[78]]`

这里没有“长度对齐”。

代码行为就是：

- 沿着 flat batch 顺序，每次拿不超过 4 行 token

### 10.2 如果当前 memory 路径用 `split_equal(4)`

这发生在：

- 多 stream KV cache
- recurrent memory
- hybrid memory 的 decode 路径

那切法就不是“按行硬切”，而是“尽量做局部等长 block”。

对这个例子，第一轮活跃 sequence 有 4 个：

- `D0`
- `D1`
- `P0`
- `P1`

因为 `n_ubatch = 4`，所以第一轮每个 sequence 只能各拿 1 个 token：

- `U0 = [D0, D1, P0[0], P1[0]]`

这轮之后：

- `D0`、`D1` 已经耗尽
- `P0` 还剩 `51`
- `P1` 还剩 `78`

现在只剩两个活跃 sequence，所以下一轮开始每个 sequence 可以各拿 2 个 token：

- `U1  = [P0[1],  P0[2],  P1[1],  P1[2]]`
- `U2  = [P0[3],  P0[4],  P1[3],  P1[4]]`
- ...
- `U25 = [P0[49], P0[50], P1[49], P1[50]]`

这之后：

- `P0` 只剩 `P0[51]`
- `P1` 还剩 `P1[51..78]`

还能再切一轮：

- `U26 = [P0[51], P1[51]]`

再往后 `P0` 耗尽，只剩 `P1` 的尾巴：

- `U27 = [P1[52], P1[53], P1[54], P1[55]]`
- ...
- `U32 = [P1[72], P1[73], P1[74], P1[75]]`
- `U33 = [P1[76], P1[77], P1[78]]`

这里也没有 padding。

真实代码做的是：

- 当前参与的 sequence set 必须一起扩展
- 不能扩展时就结束当前 `ubatch`
- 长 sequence 的尾巴留到后续 `ubatch`

### 10.3 这个例子真正说明了什么

对这个例子，代码层面的结论只有三条：

1. `llama-server` 先生成一个 flat `llama_batch`
2. `memory->init_batch()` 决定怎么把它切成 `ubatch`
3. 不同长度 sequence 不是先 pad 成矩阵，而是通过切分策略拆成多个可执行 `ubatch`

---

## 11. 最容易搞错的 4 点

### 11.1 `continuous batching` 不是 `libllama` 自己调度出来的

continuous batching 是 server 在 `update_slots()` 里做的：

- 先放 decode token
- 再放 prompt token

`libllama` 只负责消费已经构造好的 `llama_batch`。

### 11.2 `ubatch` 不是单 token

`ubatch` 是一次 graph execution 的输入。

只有当 `ubatch.n_tokens == 1` 时，看起来才像“单 token 执行”。

### 11.3 不同长度 sequence 不是自动 padding 成二维矩阵

代码里真正做的是：

- `split_simple`：按 token 行顺序切
- `split_equal`：切局部等长 block
- `split_seq`：按单个 sequence set 切

### 11.4 `n_batch` 和 `n_ubatch` 不是一回事

- `n_batch`
  - 当前一次 `llama_decode()` 最多接收多少个 token
- `n_ubatch`
  - 这次 decode 在底层每次图执行最多处理多少个 token

---

## 12. 一句话总结

`llama-server` 负责把 decode/prefill token 拼成 flat `llama_batch`；`llama_batch_allocr` 负责补齐和切分；具体 memory 实现决定用 `split_simple`、`split_equal` 还是 `split_seq`；`process_ubatch()` 再把每个 `ubatch` 作为一次完整的图执行输入跑掉。
