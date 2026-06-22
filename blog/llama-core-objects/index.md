---
title: "llama.cpp 核心对象"
date: 2026-06-20T00:00:00+00:00
lastmod: 2026-06-20T00:00:00+08:00
draft: true
description: "对照代码梳理 `llama_model`、`llama_context`、`llama_memory_i`、`llama_batch`、`llama_sampler` 以及后端/调度对象在推理中的职责"
slug: "llama-cpp-core-objects"
tags: ["llama.cpp", "core", "code-view"]
categories: ["llama.cpp"]

comments: true
math: true
---

# llama.cpp 核心对象

这篇梳理 `llama.cpp` 的核心对象/方法，包括：

| 对象/方法 | 作用 | 代码位置 |
|------|------|------|
| `llama_model` | 保存静态模型本体，包含架构、超参数、词表、权重和设备信息 | `src/llama-model.h` |
| `llama_context` | 保存一次推理会话的运行时状态 | `src/llama-context.h` |
| `llama_memory_i` | 管理 KV cache 以及 batch 到 ubatch 的记忆状态 | `src/llama-memory.h` |
| `llama_batch` | 表示一次输入 | `include/llama.h` |
| `llama_sampler` | 表示采样器对象 | `include/llama.h`、`src/llama-sampler.cpp` |
| `llama_sampler_sample()` | 把 logits 变成最终 token | `src/llama-sampler.cpp` |
| `ggml_backend_dev_t` | 表示具体设备 | `ggml/include/ggml-backend.h` |
| `ggml_backend_buffer_type_t` | 表示张量/计算 buffer 类型 | `ggml/include/ggml-backend.h` |
| `ggml_backend_sched_t` | 表示图执行调度器 | `ggml/include/ggml-backend.h` |

这几个对象里，`llama_model` 是静态数据，`llama_context` 和 `llama_memory_i` 是运行时状态，`llama_batch` 是一次输入，`llama_sampler` 是输出 token 的采样逻辑，后端对象`ggml_backend_**`负责把图和张量放到合适的设备上。

- [llama.cpp 核心对象](#llamacpp-核心对象)
  - [1. `llama_model`](#1-llama_model)
    - [1.1 属性](#11-属性)
    - [2.2 提供方法](#22-提供方法)
  - [3. `llama_context`](#3-llama_context)
    - [3.1 运行时状态](#31-运行时状态)
    - [3.2 `decode()` 入口](#32-decode-入口)
  - [4. `llama_memory_i`](#4-llama_memory_i)
    - [4.1 负责什么](#41-负责什么)
    - [4.2 典型接口](#42-典型接口)
  - [5. `llama_batch`](#5-llama_batch)
    - [5.1 数据布局](#51-数据布局)
    - [5.2 `llama_batch_get_one()`](#52-llama_batch_get_one)
  - [6. `llama_sampler`](#6-llama_sampler)
    - [6.1 接口形状](#61-接口形状)
    - [6.2 `llama_sampler_chain`](#62-llama_sampler_chain)
    - [6.3 `llama_sampler_sample()`](#63-llama_sampler_sample)
  - [7. 后端与调度](#7-后端与调度)
    - [7.1 `ggml_backend_dev_t`](#71-ggml_backend_dev_t)
    - [7.2 `ggml_backend_buffer_type_t`](#72-ggml_backend_buffer_type_t)
    - [7.3 `ggml_backend_sched_t`](#73-ggml_backend_sched_t)
  - [8. 小结](#8-小结)

## 1. `llama_model`

### 1.1 属性

`llama_model` 是“模型本身”。它从 GGUF 里把架构、超参数、词表和 tensor 读进来，这些内容将用到后续推理流程里。

```cpp
// src/llama-model.h:515-590 (llama_model)
struct llama_model {
    // ...
    std::unordered_map<std::string, std::string> gguf_kv;
    std::vector<llama_device> devices;
    std::unordered_set<llama_adapter_lora *> loras;
    struct llama_meta_device_get_split_state_userdata get_split_state_ud;
    int64_t t_load_us  = 0;
    int64_t t_start_us = 0;

    explicit llama_model(const struct llama_model_params & params);
    ~llama_model();

    void load_stats  (llama_model_loader & ml);
    void load_arch   (llama_model_loader & ml);
    void load_hparams(llama_model_loader & ml);
    void load_vocab  (llama_model_loader & ml);
    bool load_tensors(llama_model_loader & ml);

    size_t n_devices() const;
    uint32_t n_gpu_layers() const;
    llama_split_mode split_mode() const;
    bool has_tensor_overrides() const;
    const struct ggml_tensor * get_tensor(const char * name) const;
};
```

几个属性的职责是：

- `gguf_kv` 保存 GGUF 里的元数据键值
- `devices` 保存参与加载和执行的设备
- `loras` 保存挂载的 LoRA adapter
- `get_split_state_ud` 只在 tensor split 场景下用
- `t_load_us`、`t_start_us` 记录模型加载耗时

对应的方法`load_stats()`、`load_arch()`、`load_hparams()`、`load_vocab()`、`load_tensors()` 这几个方法分别把模型的不同部分加载。它们不是一层层封装同一件事，而是把“模型里有哪些东西”拆开加载。

### 2.2 提供方法

`llama_model` 被推理流程反复读取的主要是这几类接口：

- `n_devices()`：当前用了多少设备
- `n_gpu_layers()`：哪些层要放到 GPU
- `split_mode()`：怎么切分模型
- `has_tensor_overrides()`：是否有 tensor buffer override
- `get_tensor()`：按名字取 tensor

这些接口的作用不是“再加工一遍模型”，而是把内部状态变成后面 `llama_context`、`llama_memory_i`、graph builder 能直接读取的入口。

## 3. `llama_context`

### 3.1 运行时状态

`llama_context` 管的是一次推理会话的状态，不是模型权重。

```cpp
// src/llama-context.h:257-359 (llama_context)
const llama_model & model;
llama_cparams cparams;

std::unique_ptr<llama_memory_i> memory;

struct sampling_info {
    std::map<llama_seq_id, llama_sampler *> samplers;
    buffer_view<float>       logits     = {nullptr, 0};
    buffer_view<llama_token> sampled    = {nullptr, 0};
    buffer_view<float>       probs      = {nullptr, 0};
    buffer_view<llama_token> candidates = {nullptr, 0};
    // ...
} sampling;

ggml_backend_sched_ptr sched;
ggml_backend_t backend_cpu = nullptr;
std::vector<ggml_backend_ptr> backends;
std::vector<ggml_backend_buffer_type_t> backend_buft;
ggml_backend_buffer_ptr buf_output;

std::vector<int32_t> output_ids;
```

包括下面这几个成员：

- `model` 指向静态模型
- `cparams` 是当前会话参数
- `memory` 管 KV cache 和 batch/ubatch 的状态
- `sampling` 管 sampler、logits、prob、candidate token
- `sched`、`backends`、`backend_buft`、`buf_output` 管图执行和输出 buffer
- `output_ids` 把 batch 位置映射到输出槽位

### 3.2 `decode()` 入口

`llama_decode()` 只是把 batch 交给 `llama_context::decode()`。

```cpp
// src/llama-context.cpp:3451-3459 (llama_decode)
int32_t llama_decode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->decode(batch);
    if (ret != 0 && ret != 1) {
        LLAMA_LOG_ERROR("%s: failed to decode, ret = %d\n", __func__, ret);
    }

    return ret;
}
```

`llama_decode()` 本身不做额外逻辑，只是一个对外入口。真正的流程要继续看 `llama_context::decode()`。

第一步是校验输入，并把用户传入的 `llama_batch` 交给 `balloc`。这里的 `balloc->init()` 会结合 `vocab`、`memory`、`n_embd`、`n_seq_max`、`output_all` 准备后续 micro-batch 拆分需要的信息。

```cpp
// src/llama-context.cpp:1533-1588 (llama_context::decode)
int llama_context::decode(const llama_batch & batch_inp) {
    GGML_ASSERT((!batch_inp.token && batch_inp.embd) || (batch_inp.token && !batch_inp.embd)); // NOLINT

    if (!memory) {
        LLAMA_LOG_DEBUG("%s: cannot decode batches with this context (calling encode() instead)\n", __func__);
        return encode(batch_inp);
    }

    if (batch_inp.n_tokens == 0) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    const auto & vocab   = model.vocab;
    const auto & hparams = model.hparams;

    const int64_t n_vocab = vocab.n_tokens();
    const int64_t n_embd  = hparams.n_embd_inp();

    const bool output_all   = cparams.embeddings;
    const bool has_samplers = !sampling.samplers.empty();

    const uint32_t n_seq_max = cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max;

    // ...

    if (!balloc->init(batch_inp, vocab, memory.get(), n_embd, n_seq_max, output_all)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_tokens_all  = balloc->get_n_tokens();
    const uint32_t n_outputs_all = balloc->get_n_outputs();
```

第二步是处理 memory 状态。`memory_update(false)` 先处理已有的 shift/copy 请求；随后 `memory->init_batch()` 用 `balloc` 和 `n_ubatch` 准备 `llama_memory_context_i`。如果找不到可用 cache 位置，会尝试 `memory_update(true)` 做一次优化，再重新准备。

```cpp
// src/llama-context.cpp:1612-1668 (llama_context::decode)
sched_reserve();

bool did_optimize = false;

// handle any pending shifts/copies
memory_update(false);

llama_memory_context_ptr mctx;

while (true) {
    mctx = memory->init_batch(*balloc, cparams.n_ubatch, output_all);
    if (!mctx) {
        return -2;
    }

    switch (mctx->get_status()) {
        case LLAMA_MEMORY_STATUS_SUCCESS:
            {
            } break;
        case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
            {
                if (!did_optimize) {
                    did_optimize = true;

                    if (memory_update(true)) {
                        LLAMA_LOG_DEBUG("%s: retrying batch size %d after cache optimization\n", __func__, balloc->get_n_tokens());

                        continue;
                    }
                }

                LLAMA_LOG_WARN("%s: failed to find a memory slot for batch of size %d\n", __func__, balloc->get_n_tokens());

                return 1;
            }
        // ...
    }

    break;
}

// reserve output buffer
if (output_reserve(n_outputs_all) < n_outputs_all) {
    LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
    return -2;
};
```

第三步才进入真正计算。`decode()` 从 `mctx` 取出当前 `ubatch`，先计算这个 `ubatch` 有多少输出，然后调用 `process_ubatch()`。这里的 `do ... while (mctx->next())` 表明一个 batch 可能被拆成多个 `ubatch` 依次执行。

```cpp
// src/llama-context.cpp:1670-1693 (llama_context::decode)
int64_t n_outputs_prev = 0;

do {
    const auto & ubatch = mctx->get_ubatch();

    // count the outputs in this ubatch
    {
        int32_t n_outputs_new = 0;

        if (n_outputs_all == n_tokens_all) {
            n_outputs_new = ubatch.n_tokens;
        } else {
            for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
                n_outputs_new += (int32_t) (ubatch.output[i] != 0);
            }
        }

        // needs to happen before the graph is built
        n_outputs = n_outputs_new;
    }

    ggml_status status;
    const auto * res = process_ubatch(ubatch, LLM_GRAPH_TYPE_DECODER, mctx.get(), status);
```

`process_ubatch()` 做三件事：先把 memory context 应用到当前 batch；然后复用或重新构建计算图；最后设置输入并执行 graph。`model.build_graph(gparams)` 负责构图，`ggml_backend_sched_alloc_graph()` 负责给调度器分配 graph，`res->set_inputs(&ubatch)` 把当前 `ubatch` 写进图输入。

```cpp
// src/llama-context.cpp:1171-1241 (llama_context::process_ubatch)
llm_graph_result * llama_context::process_ubatch(const llama_ubatch & ubatch, llm_graph_type gtype, llama_memory_context_i * mctx, ggml_status & ret) {
    if (mctx && !mctx->apply()) {
        LLAMA_LOG_ERROR("%s: failed to apply memory context\n", __func__);
        ret = GGML_STATUS_FAILED;
        return nullptr;
    }

    auto * res = gf_res_prev.get();
    auto * gf  = res->get_gf();

    const auto gparams = graph_params(res, ubatch, mctx, gtype);

    if (!graph_reuse_disable && res->can_reuse(gparams)) {
        if (cparams.pipeline_parallel) {
            ggml_backend_sched_synchronize(sched.get());
        }

        n_reused++;
    } else {
        res->reset();

        ggml_backend_sched_reset(sched.get());
        ggml_backend_sched_set_eval_callback(sched.get(), cparams.cb_eval, cparams.cb_eval_user_data);

        gf = model.build_graph(gparams);

        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to initialize graph\n", __func__);
            ret = GGML_STATUS_FAILED;
            return nullptr;
        }

        if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {
            LLAMA_LOG_ERROR("%s: failed to allocate graph\n", __func__);
            ret = GGML_STATUS_ALLOC_FAILED;
            return nullptr;
        }
    }

    res->set_inputs(&ubatch);

    const auto status = graph_compute(res->get_gf(), ubatch.n_tokens > 1);
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: failed to compute graph, compute status: %d\n", __func__, status);
        ret = status;
        return nullptr;
    }

    ret = GGML_STATUS_SUCCESS;

    return res;
}
```

`graph_compute()` 再往下才进入后端调度器。它先根据是否 batched 选择线程数，然后调用 `ggml_backend_sched_graph_compute_async()` 提交 graph。这里说明 `llama_context` 不直接跑算子，而是把 graph 交给 `ggml_backend_sched_t`。

```cpp
// src/llama-context.cpp:2172-2199 (llama_context::graph_compute)
ggml_status llama_context::graph_compute(
            ggml_cgraph * gf,
                   bool   batched) {
    int n_threads        = batched ? cparams.n_threads_batch : cparams.n_threads;
    ggml_threadpool_t tp = batched ? threadpool_batch        : threadpool;

    if (backend_cpu != nullptr) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
        auto * set_threadpool_fn = (decltype(ggml_backend_cpu_set_threadpool) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool");
        if (set_threadpool_fn) {
            set_threadpool_fn(backend_cpu, tp);
        }
    }

    for (const auto & set_n_threads_fn : set_n_threads_fns) {
        set_n_threads_fn.second(set_n_threads_fn.first, n_threads);
    }

    auto status = ggml_backend_sched_graph_compute_async(sched.get(), gf);
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: ggml_backend_sched_graph_compute_async failed with error %d\n", __func__, status);
    }

    return status;
}
```

计算完成后，`decode()` 从 `llm_graph_result` 里取输出 tensor，并异步拷贝到 `llama_context` 的输出缓存。普通 logits 写到 `logits.data`，embedding 写到 `embd.data` 或 `embd_seq`，后端 sampler 的结果写到 `sampling.sampled`、`sampling.logits`、`sampling.probs`、`sampling.candidates`。

```cpp
// src/llama-context.cpp:1730-1828 (llama_context::decode)
auto * t_logits = res->get_logits();
auto * t_embd   = cparams.embeddings ? res->get_embd() : nullptr;

if (t_embd && res->get_embd_pooled()) {
    t_embd = res->get_embd_pooled();
}

// extract logits
if (logits.data && t_logits && n_outputs > 0 && needs_raw_logits(ubatch, sampling.samplers)) {
    ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched.get(), t_logits);
    float * logits_out = logits.data + n_outputs_prev*n_vocab;

    ggml_backend_tensor_get_async(backend_res, t_logits, logits_out, 0, n_outputs*n_vocab*sizeof(float));
}

// extract embeddings
if (embd.data && t_embd && n_outputs > 0) {
    ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd);

    switch (cparams.pooling_type) {
        case LLAMA_POOLING_TYPE_NONE:
            {
                const uint32_t n_embd_out = hparams.n_embd_out();
                float * embd_out = embd.data + n_outputs_prev*n_embd_out;
                ggml_backend_tensor_get_async(backend_embd, t_embd, embd_out, 0, n_outputs*n_embd_out*sizeof(float));
            } break;
        case LLAMA_POOLING_TYPE_MEAN:
        case LLAMA_POOLING_TYPE_CLS:
        case LLAMA_POOLING_TYPE_LAST:
            {
                auto & embd_seq_out = embd_seq;
                // ...
            } break;
        // ...
    }
}

if (has_samplers && (!res->t_sampled.empty() || !res->t_sampled_probs.empty() || !res->t_sampled_logits.empty())) {
    const auto seq_to_output_row = build_seq_to_output_row(ubatch, n_outputs_prev);
    const auto stride = n_vocab;

    copy_tensor_async_ints(res->t_sampled, sampling.sampled, seq_to_output_row, sched.get());

    copy_tensor_async_floats    (res->t_sampled_logits, sampling.logits,     stride, sampling.logits_count,     seq_to_output_row, sched.get());
    copy_tensor_async_floats    (res->t_sampled_probs,  sampling.probs,      stride, sampling.probs_count,      seq_to_output_row, sched.get());
    copy_tensor_async_candidates(res->t_candidates,     sampling.candidates, stride, sampling.candidates_count, seq_to_output_row, sched.get());
}

n_outputs_prev += n_outputs;
} while (mctx->next());
```

最后 `decode()` 更新输出映射。`output_ids` 把用户 batch 里的输出位置映射到内部连续输出槽位；如果内部顺序和用户输入顺序不同，会记录 `output_swaps`，后面读取 logits/embedding 时再按需重排。

```cpp
// src/llama-context.cpp:1828-1881 (llama_context::decode)
// set to total number of outputs in the batch, for use in llama_get_logits_ith
n_outputs = n_outputs_all;

// set output mappings
if (n_outputs > 0) {
    bool sorted_output = true;

    auto & out_ids = balloc->get_out_ids();

    for (int64_t i = 0; i < n_outputs; ++i) {
        int64_t out_id = out_ids[i];
        output_ids[out_id] = i;
        if (out_id != i) {
            sorted_output = false;
        }
    }

    if (!sorted_output && n_outputs > 1) {
        for (uint32_t i = 0; i < n_outputs - 1; ++i) {
            uint32_t j_min = i;
            for (uint32_t j = i + 1; j < n_outputs; ++j) {
                if (out_ids[j] < out_ids[j_min]) {
                    j_min = j;
                }
            }
            if (j_min == i) {
                continue;
            }
            std::swap(out_ids[i], out_ids[j_min]);
            output_swaps.push_back({ i, j_min });
        }
    }
}

return 0;
```

## 4. `llama_memory_i`

### 4.1 负责什么

`llama_memory_i` 不是模型权重缓存，而是推理过程里的“记忆层”。最典型的就是 KV cache，但接口上已经把它抽象成更通用的 memory。

```cpp
// src/llama-memory.h:68-113 (llama_memory_i)
struct llama_memory_i {
    using layer_filter_cb = std::function<bool(int32_t il)>;
    using layer_reuse_cb = std::function<int32_t(int32_t il)>;

    virtual ~llama_memory_i() = default;

    virtual llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) = 0;

    virtual llama_memory_context_ptr init_full() = 0;
    virtual llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) = 0;

    virtual bool get_can_shift() const = 0;
    virtual void clear(bool data) = 0;
    virtual bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) = 0;
    virtual void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) = 0;
    virtual void seq_keep(llama_seq_id seq_id) = 0;
    virtual void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) = 0;
    virtual void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) = 0;
    // ...
};
```

它负责三类事：

- 把 batch 拆成可处理的 `ubatch`
- 准备和更新 cache 状态
- 提供 `seq_*` 这种记忆操作

这里的 `seq_rm()`、`seq_cp()`、`seq_keep()`、`seq_add()`、`seq_div()` 都是在调整序列在 memory 里的位置和内容。也就是说，`llama_context::decode()` 不是直接操作 KV cache，而是通过 `llama_memory_i` 这个接口操作。

### 4.2 典型接口

最常见的是这三个入口：

- `init_batch()`：把当前 batch 切成一组 `ubatch`
- `init_full()`：模拟满 cache，用于最坏情况的 buffer 分配
- `init_update()`：在需要 shift/copy 的时候先准备更新

这也是为什么 `llama_context` 里单独保留了 `memory` 成员。batch、cache、ubatch 这三件事是绑在一起的。

## 5. `llama_batch`

### 5.1 数据布局

`llama_batch` 表示一次输入，它是并排数组，不是矩阵。

```cpp
// include/llama.h:228-244 (llama_batch)
typedef struct llama_batch {
    int32_t n_tokens;

    llama_token  *  token;
    float        *  embd;
    llama_pos    *  pos;
    int32_t      *  n_seq_id;
    llama_seq_id ** seq_id;
    int8_t       *  logits;
} llama_batch;
```

这几个字段分别表示：

- `token`：token id
- `embd`：输入 embedding
- `pos`：位置
- `seq_id`：属于哪个 sequence
- `logits`：这批 token 是否要输出 logits

`llama_batch` 的作用很窄，就是把一次输入打包给 `llama_decode()`。

### 5.2 `llama_batch_get_one()`

```cpp
// src/llama-batch.cpp:863-875 (llama_batch_get_one)
struct llama_batch llama_batch_get_one(
             llama_token * tokens,
                 int32_t   n_tokens) {
    return {
        /*n_tokens =*/ n_tokens,
        /*tokens   =*/ tokens,
        /*embd     =*/ nullptr,
        /*pos      =*/ nullptr,
        /*n_seq_id =*/ nullptr,
        /*seq_id   =*/ nullptr,
        /*logits   =*/ nullptr,
    };
}
```

它只做包装，不补默认值，也不做校验。

## 6. `llama_sampler`

### 6.1 接口形状

`llama_sampler` 不是一个单独的算法，而是一个带接口的对象。

```cpp
// include/llama.h:1238-1276 (llama_sampler_i / llama_sampler)
struct llama_sampler_data {
    struct ggml_tensor * logits;
    struct ggml_tensor * probs;
    struct ggml_tensor * sampled;
    struct ggml_tensor * candidates;
};

struct llama_sampler_i {
    const char *           (*name)  (const struct llama_sampler * smpl);
    void                   (*accept)(      struct llama_sampler * smpl, llama_token token);
    void                   (*apply) (      struct llama_sampler * smpl, llama_token_data_array * cur_p);
    void                   (*reset) (      struct llama_sampler * smpl);
    struct llama_sampler * (*clone) (const struct llama_sampler * smpl);
    void                   (*free)  (      struct llama_sampler * smpl);

    bool (*backend_init)(struct llama_sampler * smpl, ggml_backend_buffer_type_t buft);
    void (*backend_accept)(struct llama_sampler * smpl, struct ggml_context * ctx, struct ggml_cgraph * gf, struct ggml_tensor * selected_token);
    void (*backend_apply)(struct llama_sampler * smpl, struct ggml_context * ctx, struct ggml_cgraph * gf, struct llama_sampler_data * data);
    void (*backend_set_input)(struct llama_sampler * smpl);
};

struct llama_sampler {
    struct llama_sampler_i * iface;
    llama_sampler_context_t ctx;
};
```

这里可以直接拆成两层看：

- `llama_sampler_i` 是接口，定义一个 sampler 要提供什么能力
- `llama_sampler` 是实例，里面只有 `iface + ctx`

`apply()` 会改候选 token 集合，`accept()` 会把最终 token 喂回 sampler 状态，`backend_*` 这组接口是给后端采样用的。

### 6.2 `llama_sampler_chain`

最常用的实现是链式 sampler。

```cpp
// src/llama-sampler.h:10-34 (llama_sampler_chain)
struct llama_sampler_chain {
    llama_sampler_chain_params params;
    bool is_init = false;

    struct info {
        bool is_backend;
        llama_sampler * ptr;
    };

    std::vector<info> samplers;
    std::vector<llama_token_data> cur;

    mutable int64_t t_sample_us;
    mutable int32_t n_sample;
};
```

`llama_sampler_chain` 的关键点只有两个：

- `samplers` 保存一串 sampler
- `cur` 预分配候选 token 缓冲，给 `llama_sampler_sample()` 复用

### 6.3 `llama_sampler_sample()`

```cpp
// src/llama-sampler.cpp:806-872 (llama_sampler_sample)
llama_token llama_sampler_sample(struct llama_sampler * smpl, struct llama_context * ctx, int32_t idx) {
    const llama_token   sampled_token  = llama_get_sampled_token_ith     (ctx, idx);
    const float *       sampled_probs  = llama_get_sampled_probs_ith     (ctx, idx);
    const float *       sampled_logits = llama_get_sampled_logits_ith    (ctx, idx);
    const llama_token * sampled_ids    = llama_get_sampled_candidates_ith(ctx, idx);

    if (sampled_token != LLAMA_TOKEN_NULL) {
        return sampled_token;
    }

    // ...
    llama_sampler_apply(smpl, &cur_p);
    // ...
    llama_sampler_accept(smpl, token);
    return token;
}
```

它的动作顺序很固定：

1. 先从 `ctx` 取当前 token 的 logits / probs / candidates
2. 如果后端已经采样出 token，就直接返回
3. 否则把候选集交给 `llama_sampler_apply()`
4. 取 `selected` 位置的 token
5. 用 `llama_sampler_accept()` 记录这次结果

所以 `llama_sampler_sample()` 不是采样器本身，而是采样器对象的调用入口。

## 7. 后端与调度

### 7.1 `ggml_backend_dev_t`

`ggml_backend_dev_t` 是设备抽象，代表一个具体设备实例。

```cpp
// ggml/include/ggml-backend.h:134-165
enum ggml_backend_dev_type {
    GGML_BACKEND_DEVICE_TYPE_CPU,
    GGML_BACKEND_DEVICE_TYPE_GPU,
    GGML_BACKEND_DEVICE_TYPE_IGPU,
    GGML_BACKEND_DEVICE_TYPE_ACCEL,
    GGML_BACKEND_DEVICE_TYPE_META,
};

struct ggml_backend_dev_props {
    const char * name;
    const char * description;
    size_t memory_free;
    size_t memory_total;
    enum ggml_backend_dev_type type;
    const char * device_id;
    struct ggml_backend_dev_caps caps;
};

GGML_API void ggml_backend_dev_get_props(ggml_backend_dev_t device, struct ggml_backend_dev_props * props);
GGML_API ggml_backend_buffer_type_t ggml_backend_dev_buffer_type(ggml_backend_dev_t device);
GGML_API bool ggml_backend_dev_supports_op(ggml_backend_dev_t device, const struct ggml_tensor * op);
```

`llama_model_params.devices` 用的就是这一层对象。`llama_model` 在加载时会整理设备列表，`ggml_backend_dev_get_props()` 会拿到设备名字、显存和类型，`ggml_backend_dev_supports_op()` 会判断某个算子能不能下放到这个设备。

### 7.2 `ggml_backend_buffer_type_t`

`ggml_backend_buffer_type_t` 决定 tensor 或 compute buffer 该落在哪类内存上。

```cpp
// ggml/include/ggml-backend.h:27-31, 34-55
typedef struct ggml_backend_buffer_type * ggml_backend_buffer_type_t;

GGML_API const char *          ggml_backend_buft_name          (ggml_backend_buffer_type_t buft);
GGML_API ggml_backend_buffer_t ggml_backend_buft_alloc_buffer  (ggml_backend_buffer_type_t buft, size_t size);
GGML_API size_t                ggml_backend_buft_get_alignment (ggml_backend_buffer_type_t buft);
GGML_API bool                  ggml_backend_buft_is_host       (ggml_backend_buffer_type_t buft);
GGML_API ggml_backend_dev_t    ggml_backend_buft_get_device    (ggml_backend_buffer_type_t buft);
```

它和设备不是一回事。设备是“谁来算”，buffer type 是“数据放哪种 buffer”。`llama_context` 里保存的 `backend_buft` 和 `buf_output` 就是在处理这层事情。

### 7.3 `ggml_backend_sched_t`

```cpp
// ggml/include/ggml-backend.h:305-308
typedef struct ggml_backend_sched * ggml_backend_sched_t;
```

`llama_context` 里有 `sched` 成员，推理时它负责把 graph 节点分配到后端并组织执行。它和 `backends`、`backend_buft`、`buf_output` 是同一组运行时对象。

## 8. 小结

- `llama_model` 管静态模型，负责把 GGUF 里的架构、词表、权重和设备信息装起来
- `llama_context` 管运行时状态，负责把 memory、sampler、backend 和输出缓冲串起来
- `llama_memory_i` 管 KV cache 和 batch/ubatch 的记忆状态
- `llama_batch` 管一次输入
- `llama_sampler` 管采样规则，`llama_sampler_sample()` 只是它的调用入口
- `ggml_backend_dev_t`、`ggml_backend_buffer_type_t`、`ggml_backend_sched_t` 负责把推理图落到具体设备上
