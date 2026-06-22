---
title: "llama.cpp 模型结构"
date: 2026-04-23T00:00:00+00:00
lastmod: 2026-05-21T00:00:00+08:00
draft: true
description: "对照代码梳理 llama_model、llama_layer、llm_arch、load_tensors 与 src/models/*.cpp 的协作关系"
slug: "llama-cpp-model-organization"
tags: ["llama.cpp", "model", "code-view"]
categories: ["llama.cpp"]

comments: true
math: true
---

# llama.cpp 模型结构

- [llama.cpp 模型结构](#llamacpp-模型结构)
  - [1. 整体分层](#1-整体分层)
    - [1.1 文件格式层](#11-文件格式层)
    - [1.2 静态模型对象层](#12-静态模型对象层)
    - [1.3 架构抽象层](#13-架构抽象层)
    - [1.4 运行时构图层](#14-运行时构图层)
  - [2. 中央注册表：`llm_arch`](#2-中央注册表llm_arch)
  - [3. 统一命名系统：`LLM_KV` 和 `LLM_TN`](#3-统一命名系统llm_kv-和-llm_tn)
    - [3.1 `LLM_KV`](#31-llm_kv)
    - [3.2 `LLM_TN`](#32-llm_tn)
    - [3.3 `llm_tensor_info`](#33-llm_tensor_info)
  - [4. `llama_model`：统一的静态模型对象](#4-llama_model统一的静态模型对象)
    - [4.1 模型身份字段](#41-模型身份字段)
    - [4.2 全局张量字段](#42-全局张量字段)
    - [4.3 `layers`](#43-layers)
    - [4.4 运行支撑字段](#44-运行支撑字段)
  - [5. `llama_layer`：超集式层结构](#5-llama_layer超集式层结构)
    - [5.1 为什么这么设计](#51-为什么这么设计)
    - [5.2 这不是“所有字段都有效”](#52-这不是所有字段都有效)
  - [6. 模型加载时，怎么把权重填进这些字段](#6-模型加载时怎么把权重填进这些字段)
    - [6.1 每种架构自己决定需要哪些字段](#61-每种架构自己决定需要哪些字段)
    - [6.2 这也是为什么 `src/llama-model.cpp` 很长](#62-这也是为什么-srcllama-modelcpp-很长)
  - [7. `src/models/*.cpp`：每个架构一份构图实现](#7-srcmodelscpp每个架构一份构图实现)
    - [7.1 分发入口在 `llama_model::build_graph()`](#71-分发入口在-llama_modelbuild_graph)
    - [7.2 每个 builder 不一定完全独立](#72-每个-builder-不一定完全独立)
  - [8. `llm_graph_context`：统一构图基类](#8-llm_graph_context统一构图基类)
    - [8.1 这层的意义](#81-这层的意义)
    - [8.2 用 `src/models/llama.cpp` 看最清楚](#82-用-srcmodelsllamacpp-看最清楚)
  - [9. `create_memory()`：模型结构还决定运行态 memory 类型](#9-create_memory模型结构还决定运行态-memory-类型)
  - [10. 一张清晰的组织图](#10-一张清晰的组织图)
  - [11. 为什么这种组织方式适合 llama.cpp](#11-为什么这种组织方式适合-llamacpp)
  - [12. 如果你想快速上手这一层源码，推荐阅读顺序](#12-如果你想快速上手这一层源码推荐阅读顺序)
  - [13. 以 `src/models/qwen35.cpp` 为例，具体看一次“模型结构如何落地”](#13-以-srcmodelsqwen35cpp-为例具体看一次模型结构如何落地)
    - [13.1 先看它的结构信号来自哪里](#131-先看它的结构信号来自哪里)
    - [13.2 它在 `llama_model` 里实际占用了哪些字段](#132-它在-llama_model-里实际占用了哪些字段)
      - [全局字段](#全局字段)
      - [每层公共字段](#每层公共字段)
      - [full attention 层会额外填](#full-attention-层会额外填)
      - [linear attention 层会额外填](#linear-attention-层会额外填)
    - [13.3 它为什么会走 hybrid memory](#133-它为什么会走-hybrid-memory)
    - [13.4 `qwen35.cpp` 的构图主线是什么](#134-qwen35cpp-的构图主线是什么)
    - [13.5 full attention 分支长什么样](#135-full-attention-分支长什么样)
    - [13.6 linear attention 分支长什么样](#136-linear-attention-分支长什么样)
    - [13.7 FFN 分支反而比较简单](#137-ffn-分支反而比较简单)
    - [13.8 残差和 norm 的组织方式](#138-残差和-norm-的组织方式)
    - [13.9 从这个例子能看出 `llama.cpp` 的哪几个设计点](#139-从这个例子能看出-llamacpp-的哪几个设计点)
  - [14. 最终结论](#14-最终结论)
    - [14.1 `llama.cpp` 的模型结构不是面向单一架构设计的](#141-llamacpp-的模型结构不是面向单一架构设计的)
    - [14.2 核心组织方式是什么](#142-核心组织方式是什么)
    - [14.3 `llama_layer` 为什么那么大](#143-llama_layer-为什么那么大)
    - [14.4 真正应该抓住的边界](#144-真正应该抓住的边界)


本文对照源码梳理 `llama.cpp` 的模型结构组织方式，代码基线[`ggml-org/llama.cpp@30dce2c`](https://github.com/ggml-org/llama.cpp/tree/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba)，**`llama.cpp` 把“模型结构”拆成两层：`llama_model` 保存静态结构，`src/models/*.cpp` 把结构组装成计算图。** 代码逻辑对应如下：

| 阶段 | 对照代码 | 重点 |
|------|----------|------|
| 架构识别 | `src/llama-arch.h`、`src/llama-arch.cpp` | `llm_arch`、`LLM_KV`、`LLM_TN` 如何描述模型类型和张量命名 |
| 静态容器 | `src/llama-model.h` | `llama_model`、`llama_layer` 如何保存加载后的权重句柄 |
| 权重填充 | `src/llama-model.cpp` 的 `llama_model::load_tensors(...)` | 每种架构怎么把 GGUF tensor 填到统一字段里 |
| 运行态选择 | `llama_model::create_memory(...)` | 不同架构如何选择 KV、recurrent 或 hybrid memory |
| 构图分发 | `llama_model::build_graph(...)`、`src/models/*.cpp` | 静态结构如何分发给具体 graph builder |
| 具体例子 | `src/models/qwen35.cpp` | 用一份 hybrid 架构代码看结构如何落地 |

---

## 1. 整体分层

阅读 `llama.cpp` 的“模型结构”时，建议先分清 4 层：

### 1.1 文件格式层

这一层是：

- GGUF 里有哪些 KV
- GGUF 里有哪些 tensor

它回答的是：

- 模型文件怎么描述自己

相关代码：

- [`ggml/include/gguf.h`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/ggml/include/gguf.h)
- [`src/llama-model-loader.cpp`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src/llama-model-loader.cpp)

### 1.2 静态模型对象层

这一层是：

- `llama_model`
- `llama_layer`

它回答的是：

- 模型加载进内存之后，C++ 对象长什么样

相关代码：

- [`src/llama-model.h`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src/llama-model.h)
- [`src/llama-model.cpp`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src/llama-model.cpp)

### 1.3 架构抽象层

这一层是：

- `llm_arch`
- `llm_tensor`
- `llm_tensor_info`
- `LLM_KV`
- `LLM_TN`

它回答的是：

- 每种架构怎么命名
- 每种权重属于输入层、重复层还是输出层
- 这些张量通常参与什么算子

相关代码：

- [`src/llama-arch.h`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src/llama-arch.h)
- [`src/llama-arch.cpp`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src/llama-arch.cpp)

### 1.4 运行时构图层

这一层是：

- `llm_graph_context`
- `llama_model::build_graph(...)`
- `src/models/*.cpp`

它回答的是：

- 这些静态权重在推理时怎么连成一张图

相关代码：

- [`src/llama-graph.h`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src/llama-graph.h)
- [`src/llama-model.cpp`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src/llama-model.cpp)
- [`src/models`](https://github.com/ggml-org/llama.cpp/tree/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src/models)

---

## 2. 中央注册表：`llm_arch`

所有架构的入口都先汇总在：

- [`src/llama-arch.h`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src/llama-arch.h)

核心枚举是：

- `enum llm_arch`

里面列出了当前支持的架构，例如：

- `LLM_ARCH_LLAMA`
- `LLM_ARCH_QWEN2`
- `LLM_ARCH_GEMMA`
- `LLM_ARCH_DEEPSEEK2`
- `LLM_ARCH_MAMBA`
- `LLM_ARCH_RWKV7`

这一步很重要，因为后面几乎所有大分发都基于 `arch`：

- `load_hparams()` 要按 `arch` 读取不同字段
- `load_tensors()` 要按 `arch` 创建不同权重集合
- `create_memory()` 要按 `arch` 选 KV/recurrent/hybrid memory
- `build_graph()` 要按 `arch` 选具体 graph builder

所以可以把 `llm_arch` 理解成：

**整个模型系统的主路由键。**

---

## 3. 统一命名系统：`LLM_KV` 和 `LLM_TN`

这套系统是 `llama.cpp` 支撑多模型的关键之一。

### 3.1 `LLM_KV`

`LLM_KV` 用来生成 GGUF 里的 metadata key。

例如：

- `general.architecture`
- 某架构下的 `context_length`
- 某架构下的 `block_count`

它解决的问题是：

- 不同模型架构虽然共享很多概念，但 GGUF key 的前缀和命名需要统一生成

### 3.2 `LLM_TN`

`LLM_TN` 用来生成 tensor 名。

源码注释给了很清楚的例子：

- `tn(LLM_TENSOR_OUTPUT)` -> `output`
- `tn(LLM_TENSOR_TOKEN_EMBD, "bias")` -> `token_embd.bias`
- `tn(LLM_TENSOR_ATTN_NORM, "weight", 3)` -> `blk.3.attn_norm.weight`

也就是说，`llama.cpp` 不是靠手写字符串到处找：

- `"blk.12.attn_q.weight"`
- `"blk.12.attn_k.weight"`

而是通过：

- 架构
- 张量类别
- suffix
- block id

统一生成名字。

### 3.3 `llm_tensor_info`

在 [`src/llama-arch.cpp`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src/llama-arch.cpp) 里还有一张重要映射表：

- `LLM_TENSOR_INFOS`

它把每种 `llm_tensor` 映射到：

- `llm_tensor_layer`
  - input / repeating / output
- `ggml_op`
  - 这个张量通常用于什么 op

例如：

- token embedding 对应 `GET_ROWS`
- output 对应 `MUL_MAT`
- rope factors 对应 `ROPE`
- MoE experts 常对应 `MUL_MAT_ID`

这张表的作用不是“真正执行算子”，而是：

- 给 loader 和 backend buffer 选择提供结构信息

所以这层本质上是：

**模型结构的“元描述表”。**

---

## 4. `llama_model`：统一的静态模型对象

真正承载模型的是：

- [`src/llama-model.h`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src/llama-model.h)

里的：

- `struct llama_model`

它并不是“某一种模型”的类，而是：

- **所有支持架构共享的总模型容器**

它里面主要有几类字段。

### 4.1 模型身份字段

例如：

- `type`
- `arch`
- `name`
- `hparams`
- `vocab`

这一组告诉 runtime：

- 这是什么模型
- 规模多大
- 超参数是什么
- tokenizer/vocab 是什么

### 4.2 全局张量字段

例如：

- `tok_embd`
- `type_embd`
- `pos_embd`
- `output_norm`
- `output`
- `cls`

这些张量不属于“某一层 block”，而属于：

- 输入端
- 输出端
- 分类头

### 4.3 `layers`

最核心的部分是：

- `std::vector<llama_layer> layers`

也就是：

- 模型的重复层列表

这意味着 `llama.cpp` 把绝大多数 decoder/encoder block 看成：

- 一组结构相似的 repeating layers

### 4.4 运行支撑字段

还有一些不直接体现“网络结构”，但对模型运行很关键：

- `devices`
- `tensors_by_name`
- `loras`
- `gguf_kv`

所以 `llama_model` 既是：

- 模型权重结构对象

也是：

- 模型运行的资源持有者

---

## 5. `llama_layer`：超集式层结构

如果你第一次看 [`src/llama-model.h`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src/llama-model.h) 的 `llama_layer`，会觉得它非常大。

这不是偶然，而是它采用了一种典型策略：

- **做一个“超集 struct”**

也就是：

- 把所有已支持架构可能用到的层内权重字段都塞进去

例如它里面会同时出现：

- 标准 attention 的 `wq/wk/wv/wo`
- fused QKV 的 `wqkv`
- MoE 的 `ffn_gate_inp / ffn_*_exps`
- Mamba/SSM 的 `ssm_*`
- RWKV 的 `time_mix_* / channel_mix_*`
- rope factors
- 各类 scale / norm / bias

### 5.1 为什么这么设计

因为 `llama.cpp` 支持的模型已经很多：

- 经典 Transformer
- MoE
- Mamba
- RWKV
- Hybrid
- 多模态变体

如果每种架构都单独定义一套完整 C++ 模型类：

- 加载器会非常复杂
- graph builder 接口也很难统一

所以它选择：

- 用一个大而统一的 `llama_layer`
- 某架构只填自己会用到的字段

这是一种工程上很实用的取舍：

- 可读性差一些
- 但加载和构图接口统一

### 5.2 这不是“所有字段都有效”

要特别注意：

- `llama_layer` 里的大部分指针，在某个具体架构下其实是 `nullptr`

例如 LLaMA 架构大致只会用到：

- `attn_norm`
- `wq/wk/wv/wo` 或 `wqkv`
- `ffn_norm`
- `ffn_gate/ffn_up/ffn_down`
- `rope_freqs` 或 longrope factors

而像：

- `ssm_*`
- `time_mix_*`

这些对 LLaMA 来说通常没有意义。

所以 `llama_layer` 更准确的理解是：

- **支持全家桶模型的通用权重槽位表**

---

## 6. 模型加载时，怎么把权重填进这些字段

这个过程在：

- [`src/llama-model.cpp`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src/llama-model.cpp)

里完成，尤其是：

- `llama_model::load_tensors(...)`

它内部有一个很长的：

- `switch (arch)`

### 6.1 每种架构自己决定需要哪些字段

例如 LLaMA 分支会做：

- `tok_embd`
- `output_norm`
- `output`
- 每层的 `attn_norm`
- 每层的 `wq/wk/wv/wo` 或 `wqkv`
- 每层的 `ffn_norm`
- 每层的 `ffn_gate/ffn_up/ffn_down`

而其他架构分支会填不同字段。

所以模型结构不是靠 C++ 继承树在“类型层”区分，而是靠：

- **同一个 `llama_model`，在 `load_tensors()` 时按 `arch` 填出不同的有效字段集合**

### 6.2 这也是为什么 `src/llama-model.cpp` 很长

因为这个文件承担了“架构到静态权重结构”的映射工作。

可以把它理解成：

- **模型 schema materializer**

---

## 7. `src/models/*.cpp`：每个架构一份构图实现

静态权重有了之后，还需要把它们变成运行时图。

这部分在：

- [`src/models`](https://github.com/ggml-org/llama.cpp/tree/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src/models)

目录下。

你会看到：

- `llama.cpp`
- `qwen2.cpp`
- `gemma.cpp`
- `deepseek2.cpp`
- `mamba.cpp`
- `rwkv7.cpp`

基本是一种：

- **一个架构（或一组相近架构）一个 builder 文件**

的组织方式。

### 7.1 分发入口在 `llama_model::build_graph()`

[`src/llama-model.cpp`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src/llama-model.cpp) 里的：

- `llama_model::build_graph(const llm_graph_params & params)`

会根据 `arch` 做一次大分发：

- `LLM_ARCH_LLAMA` -> `llm_build_llama`
- `LLM_ARCH_QWEN2` -> `llm_build_qwen2`
- `LLM_ARCH_GEMMA` -> `llm_build_gemma`
- `LLM_ARCH_RWKV7` -> `llm_build_rwkv7`

这一步本质上是：

- **静态模型对象 -> 对应架构的 graph builder**

### 7.2 每个 builder 不一定完全独立

在 [`src/models/models.h`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src/models/models.h) 里可以看到：

- 有大量具体 builder
- 也有一些 base builder

例如：

- `llm_build_mamba_base`
- `llm_build_delta_net_base`
- `llm_build_rwkv6_base`
- `llm_build_rwkv7_base`

这说明 `llama.cpp` 的组织不是简单的“一个文件一个完全独立实现”，而是：

- **共性逻辑抽到 base builder**
- **具体架构只写差异部分**

---

## 8. `llm_graph_context`：统一构图基类

这层在：

- [`src/llama-graph.h`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src/llama-graph.h)

里的：

- `struct llm_graph_context`

这是整个模型结构组织最关键的“公共抽象”之一。

它把构图时需要的公共信息都统一带上：

- `arch`
- `hparams`
- `cparams`
- `ubatch`
- `mctx`
- `cross`
- `samplers`
- `ggml_context`
- `ggml_cgraph`

并提供一大批通用构图积木，例如：

- `build_inp_embd`
- `build_inp_pos`
- `build_qkv`
- `build_norm`
- `build_ffn`
- `build_moe_ffn`
- `build_attn`
- `build_rs`
- `build_pooling`
- `build_sampling`

### 8.1 这层的意义

这意味着每个架构 builder 都不用从零写：

- token 输入怎么接
- qkv 怎么做
- norm 怎么做
- KV attention 输入怎么准备

而是可以：

- 复用统一积木
- 只写本架构的层连接方式

### 8.2 用 `src/models/llama.cpp` 看最清楚

例如：

- [`src/models/llama.cpp`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src/models/llama.cpp)

里 `llm_build_llama` 的写法就非常典型：

1. `build_inp_embd(model.tok_embd)`
2. `build_inp_pos()`
3. `build_attn_inp_kv()` 或 no-cache 版本
4. 每层：
   - `build_norm`
   - `build_qkv`
   - `ggml_rope_ext`
   - `build_attn`
   - `build_ffn` 或 `build_moe_ffn`
5. 最后：
   - `build_norm`
   - 输出头
   - `ggml_build_forward_expand`

这说明每个架构 builder 其实是在做：

- **用统一构图原语写一份该架构的 forward 拓扑**

---

## 9. `create_memory()`：模型结构还决定运行态 memory 类型

模型结构不只是权重和图，还是：

- 该模型运行时需要哪种 memory 语义

这个分发在：

- [`src/llama-model.cpp`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src/llama-model.cpp)

里的：

- `llama_model::create_memory(...)`

它会根据 `arch` 和模型特征决定：

- `nullptr`
  - 对某些 encoder/特殊模型不需要 decoder memory
- `llama_kv_cache`
  - 标准 Transformer KV cache
- `llama_kv_cache_iswa`
  - 带 SWA 的 KV
- `llama_memory_recurrent`
  - recurrent 模型
- `llama_memory_hybrid`
  - hybrid 模型

这说明在 `llama.cpp` 里，“模型结构”除了网络拓扑之外，还隐含决定：

- **它应该配什么运行时状态容器**

---

## 10. 一张清晰的组织图

可以把 `llama.cpp` 的模型结构组织方式压缩成下面这张图：

1. GGUF metadata 读出 `arch / hparams / tensor names`
2. `llm_arch + LLM_TN + llm_tensor_info` 统一解释这些名字和张量类型
3. `load_tensors()` 按 `arch` 把权重填进 `llama_model` / `llama_layer`
4. `create_memory()` 按 `arch` 选择 KV/recurrent/hybrid memory
5. `build_graph()` 按 `arch` 分发到 `src/models/*.cpp`
6. 各架构 builder 基于 `llm_graph_context` 的公共构图积木拼图

所以真正的设计思路是：

- **统一数据结构**
- **统一命名系统**
- **统一构图积木**
- **按架构分发差异逻辑**

---

## 11. 为什么这种组织方式适合 llama.cpp

因为 `llama.cpp` 面临的不是“支持 2 个模型”，而是：

- 大量架构
- 大量量化类型
- CPU/GPU/Metal/Vulkan/SYCL 多后端
- 不同 memory 语义

如果每个架构都独立写一套：

- model class
- loader
- graph builder
- memory class

那代码量会很快失控。

当前这种方式虽然代价是：

- `llama_layer` 很大
- `load_tensors()` 和 `build_graph()` 的 `switch` 很长

但它换来了：

- loader 统一
- runtime 统一
- backend 统一
- 新模型可以按现有骨架接入

这是一种很典型的：

- **系统规模优先于局部优雅性**

的工程实现。

---

## 12. 如果你想快速上手这一层源码，推荐阅读顺序

建议按下面顺序读：

1. [`src/llama-arch.h`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src/llama-arch.h)
2. [`src/llama-arch.cpp`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src/llama-arch.cpp)
3. [`src/llama-model.h`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src/llama-model.h)
4. [`src/llama-model.cpp`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src/llama-model.cpp)
5. [`src/llama-graph.h`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src/llama-graph.h)
6. 先挑一个熟悉的架构，例如 [`src/models/llama.cpp`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src/models/llama.cpp)
7. 再去看相近架构，例如 `qwen2.cpp`、`gemma.cpp`

这样你会比较快地建立“骨架 + 特例”的感觉。

---

## 13. 以 `src/models/qwen35.cpp` 为例，具体看一次“模型结构如何落地”

前面讲的是抽象分层。这里拿：

- [`src/models/qwen35.cpp`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src/models/qwen35.cpp)

做一个具体例子。

这个例子很有代表性，因为 `Qwen3.5` 不是纯标准 Transformer，而是：

- **hybrid 架构**
  - 一部分层是 full attention
  - 一部分层是 linear attention / gated delta net

这能很好地说明：

- `llama_model` 的“超集字段设计”
- `create_memory()` 的 hybrid 分发
- `src/models/*.cpp` 如何在统一骨架下表达结构差异

### 13.1 先看它的结构信号来自哪里

在 [`src/llama-model.cpp`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src/llama-model.cpp) 的 `LLM_ARCH_QWEN35` 分支里，会读入：

- `f_norm_rms_eps`
- `rope_sections`
- `ssm_d_conv`
- `ssm_d_inner`
- `ssm_d_state`
- `ssm_dt_rank`
- `ssm_n_group`

然后还会基于：

- `full_attention_interval`

去设置：

- `hparams.recurrent_layer_arr[i]`

核心逻辑是：

- `(i + 1) % full_attn_interval != 0` 的层被标记为 recurrent layer

这等于说，Qwen3.5 的“层类型模式”不是写死在 `qwen35.cpp` 文件里，而是先由：

- GGUF metadata -> `hparams`

这条线决定。

也就是说：

**Qwen3.5 的结构不只是“有哪些权重”，还包括“每一层到底是 full attention 还是 linear attention”。**

### 13.2 它在 `llama_model` 里实际占用了哪些字段

在 `load_tensors()` 的 `LLM_ARCH_QWEN35` 分支里，能看到它只会填 `llama_layer` 里的一部分字段。

#### 全局字段

它会填：

- `tok_embd`
- `output_norm`
- `output`

这和普通 decoder LM 很像。

#### 每层公共字段

不管是哪一类层，都会填：

- `attn_norm`
- `attn_post_norm`
- `ffn_gate`
- `ffn_up`
- `ffn_down`

这说明每一层都有：

- attention 前的 RMSNorm
- attention 后再做一层 post-attention norm
- 一个普通 dense FFN

#### full attention 层会额外填

对于 `!hparams.is_recurrent(i)` 的层，会填：

- `wq / wk / wv` 或 fused 形式
- `wo`
- `attn_q_norm`
- `attn_k_norm`

也就是一套比较标准的：

- Q/K/V projection
- output projection
- Q/K RMSNorm
- MRoPE

#### linear attention 层会额外填

对于 recurrent layer，会填：

- `wqkv`
- `wqkv_gate`
- `ssm_conv1d`
- `ssm_dt`
- `ssm_a`
- `ssm_beta`
- `ssm_alpha`
- `ssm_norm`
- `ssm_out`

也就是说，这类层完全不走传统：

- `wq/wk/wv/wo`

而是走一套：

- QKV mixed projection
- gate projection
- 卷积状态
- delta-net / recurrent state
- gated normalization
- 输出投影

这正好说明了 `llama_layer` 为什么要做成“超集 struct”：

- 同一个 `layers[i]`
- 对 full attention 层，有效字段是一套
- 对 linear attention 层，有效字段又是另一套

### 13.3 它为什么会走 hybrid memory

在 [`src/llama-model.cpp`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src/llama-model.cpp) 的 `create_memory()` 里，Qwen3.5 属于：

- `llm_arch_is_hybrid(arch)`

这意味着它不会只用：

- 纯 KV cache

也不会只用：

- 纯 recurrent memory

而是会用：

- `llama_memory_hybrid`

或者带 SWA 的：

- `llama_memory_hybrid_iswa`

这和它的层结构完全一致：

- full attention 层需要 KV 风格 memory
- linear attention 层需要 recurrent state 风格 memory

所以从这个例子可以看出：

- **模型结构不仅决定 graph builder，也决定 runtime memory 类型**

### 13.4 `qwen35.cpp` 的构图主线是什么

看 [`src/models/qwen35.cpp`](https://github.com/ggml-org/llama.cpp/blob/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba/src/models/qwen35.cpp) 的构造函数，整体拓扑其实非常清晰：

1. `build_inp_embd(model.tok_embd)`
2. `build_inp_mem_hybrid()`
3. `build_inp_pos()`
4. `build_inp_out_ids()`
5. 遍历每一层
6. 最后 `output_norm + lm_head`

这里最关键的一句是：

```cpp
if (hparams.is_recurrent(il)) {
    cur = build_layer_attn_linear(inp->get_recr(), cur, il);
} else {
    cur = build_layer_attn(inp->get_attn(), cur, inp_pos, sections, il);
}
```

这句基本把 Qwen3.5 的结构讲完了：

- 同一个模型
- 同一个 `layers` 数组
- 但每层按 `is_recurrent(il)` 分流到两种不同 attention 机制

### 13.5 full attention 分支长什么样

`build_layer_attn(...)` 这条线大致是：

1. 先做 `wq`
   - 但这里的 `wq` 不是单纯 query，而是 **query + gate 的联合投影**
2. 从 `Qcur_full` 里切出：
   - `Qcur`
   - `gate`
3. `wk` / `wv` 单独投影
4. 对 Q/K 做 RMSNorm
5. 对 Q/K 做 `ggml_rope_multi`
6. 调 `build_attn(...)` 做 full attention
7. 对 attention 输出再乘一个 gate sigmoid
8. 最后过 `wo`

这说明 Qwen3.5 的 full attention 层不是最朴素的 LLaMA 结构，而是额外带了：

- query-gate joint projection
- attention output gating
- MRoPE sections

也就是说，同样是“attention 层”，`src/models/qwen35.cpp` 里已经体现出架构特有的连接方式了。

### 13.6 linear attention 分支长什么样

`build_layer_attn_linear(...)` 这条线更能体现 `llama.cpp` 的结构组织能力。

它主要做：

1. `build_qkvz(...)`
   - 产生混合的 `qkv_mixed`
   - 以及一个独立的 `z`
2. 再算：
   - `beta`
   - `alpha`
   - `gate`
3. 从 hybrid memory 里取：
   - 卷积状态
   - recurrent state
4. 调 `ggml_ssm_conv(...)`
5. 从卷积输出中切出：
   - `q_conv`
   - `k_conv`
   - `v_conv`
6. 做 `l2_norm`
7. 调 `build_delta_net(...)`
8. 把新 recurrent state 回写 memory
9. 再做一次 `build_norm_gated(...)`
10. 过 `ssm_out`

这一段非常典型地说明：

- `qwen35.cpp` 不是“把几种现成层堆一下”
- 而是在统一 `ggml` 图系统上，表达了一个相当具体的 hybrid 层内部结构

### 13.7 FFN 分支反而比较简单

`build_layer_ffn(...)` 里明确写着：

- Qwen3.5 不使用 MoE FFN

所以它直接走：

- `build_ffn(...)`

也就是普通 dense FFN：

- `ffn_up`
- `ffn_gate`
- `ffn_down`

这点也能反过来解释为什么：

- `qwen35.cpp` 和 `qwen35moe.cpp`

会拆成两个文件。

它们的 attention / linear attention 大框架几乎一致，但：

- FFN 部分一个是 dense
- 一个是 MoE

### 13.8 残差和 norm 的组织方式

Qwen3.5 的层内组织也值得注意：

1. `attn_norm`
2. attention 分支
3. attention residual add
4. `attn_post_norm`
5. FFN
6. FFN residual add

所以它不是最常见的“attn_norm + ffn_norm”二段式，而是：

- 先 `attn_norm`
- 再 `attn_post_norm`

这也解释了为什么 `load_tensors()` 里它会专门填：

- `layer.attn_post_norm`

### 13.9 从这个例子能看出 `llama.cpp` 的哪几个设计点

Qwen3.5 这个例子最能说明 4 件事：

1. `llama_layer` 的大字段集合是有必要的。
   - 因为同一模型内部就可能混用不同层机制。

2. `hparams` 不只是超参数表，还是结构开关表。
   - `is_recurrent(il)` 直接决定每层怎么构图。

3. `create_memory()` 和 `build_graph()` 是联动的。
   - hybrid layer 需要 hybrid memory。

4. `src/models/*.cpp` 真正承担的是“架构级 forward 拓扑表达”。
   - 它不是简单胶水代码，而是模型结构本体的一部分。

---

## 14. 最终结论

### 14.1 `llama.cpp` 的模型结构不是面向单一架构设计的

它从一开始就是：

- 面向多架构统一 runtime 的设计

### 14.2 核心组织方式是什么

就是：

- `llm_arch` 做中心分发
- `LLM_TN / llm_tensor_info` 做统一命名与元描述
- `llama_model / llama_layer` 做统一静态模型对象
- `src/models/*.cpp` 做按架构分开的运行时构图

### 14.3 `llama_layer` 为什么那么大

因为它不是某一个模型的层定义，而是：

- 所有已支持模型层权重的“超集容器”

### 14.4 真正应该抓住的边界

阅读 `llama.cpp` 时，把这两个边界抓住最重要：

- **静态模型结构**：`llama_model` / `llama_layer`
- **运行时模型拓扑**：`llm_graph_context` / `src/models/*.cpp`

抓住这两个边界，后面看 loader、decode、backend 才不会混在一起。
