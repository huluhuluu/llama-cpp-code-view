---
title: "llama.cpp 模型加载"
date: 2026-04-23T00:00:00+00:00
lastmod: 2026-06-20T00:00:00+08:00
draft: false
description: "按 `llama_model_load_from_file()` 的调用链梳理 GGUF 读取、metadata 落位和权重装载"
slug: "llama-cpp-model-loading"
tags: ["llama.cpp", "gguf", "model-loading"]
categories: ["llama.cpp"]

comments: true
math: true
---

# llama.cpp 模型加载

- [llama.cpp 模型加载](#llamacpp-模型加载)
  - [1. 代码逻辑](#1-代码逻辑)
    - [1.1 加载入口](#11-加载入口)
    - [1.2 加载函数](#12-加载函数)
    - [1.2.1 模型对象](#121-模型对象)
    - [1.2.2 设备列表](#122-设备列表)
    - [1.2.3 GGUF加载](#123-gguf加载)
    - [1.3 读取器](#13-读取器)
      - [1.3.1 初始化](#131-初始化)
      - [1.3.2 读取主文件](#132-读取主文件)
      - [1.3.3 处理分片](#133-处理分片)
      - [1.3.4 收尾](#134-收尾)
    - [1.4 使用读取器加载](#14-使用读取器加载)
      - [1.4.1 架构](#141-架构)
      - [1.4.2 超参数](#142-超参数)
      - [1.4.3 词表](#143-词表)
      - [1.4.4 权重](#144-权重)
    - [1.5 结果](#15-结果)
    - [1.6 加载流程图](#16-加载流程图)
    - [1.7 小结](#17-小结)

本文按 `examples/simple/simple.cpp` 触发的 `llama_model_load_from_file()` 路径，梳理 `llama.cpp` 的模型加载路径，代码基线是 [`ggml-org/llama.cpp@30dce2c`](https://github.com/ggml-org/llama.cpp/tree/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba)。

## 1. 代码逻辑

模型加载的源码顺序是：

| 阶段 | 代码入口 | 作用 |
|------|----------|------|
| 入口 | `llama_model_load_from_file()` | 从文件名进入模型加载 |
| 主控 | `llama_model_load_from_file_impl()`、`llama_model_load()` | 检查参数、建 `llama_model`、串起各阶段 |
| 读取器 | `llama_model_loader` | 读 GGUF、建 `weights_map`、处理 split |
| 架构 | `llama_model::load_arch()` | 把 `general.architecture` 落成 `arch` |
| 超参数 | `llama_model::load_hparams()` | 把 KV 元数据落到 `hparams` |
| 词表 | `llama_model::load_vocab()` | 把 tokenizer / vocab 读进 `llama_model` |
| 权重 | `llama_model::load_tensors()` | 创建 tensor、分配 buffer、读入数据 |

### 1.1 加载入口

`examples/simple/simple.cpp` 里是这样调用的：

```cpp
// examples/simple/simple.cpp:86-89
int main(int argc, char ** argv) {
    // ...
    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = ngl;

    llama_model * model = llama_model_load_from_file(model_path.c_str(), model_params);
    // ...
}
```

上层只传模型路径和参数，真正的加载逻辑在 `llama_model_load_from_file()` 中。

这里传入的参数是 `llama_model_params`。它是模型加载阶段的配置结构，包括：

```cpp
// include/llama.h:286-319 (struct llama_model_params)
struct llama_model_params {
    ggml_backend_dev_t * devices;                               // 参与加载的后端设备列表
    const struct llama_model_tensor_buft_override * tensor_buft_overrides; // 张量 buffer 类型覆盖

    int32_t n_gpu_layers;                                       // 需要放到 GPU 的层数
    enum llama_split_mode split_mode;                           // 多 GPU 的切分方式
    int32_t main_gpu;                                           // 单卡模式下使用的主 GPU
    const float * tensor_split;                                 // 各 GPU 的张量分配比例

    llama_progress_callback progress_callback;                  // 加载进度回调
    void * progress_callback_user_data;                         // 进度回调上下文

    const struct llama_model_kv_override * kv_overrides;        // GGUF 元数据 KV 覆盖

    bool vocab_only;                                            // 只加载词表，不加载权重
    bool use_mmap;                                              // 优先使用 mmap 读模型
    bool use_direct_io;                                         // 使用 direct IO 读模型
    bool use_mlock;                                             // 尽量把模型锁在内存里
    bool check_tensors;                                         // 校验张量数据
    bool use_extra_bufts;                                       // 允许使用额外 buffer 类型
    bool no_host;                                               // 禁用 host buffer
};
```

`examples/simple/simple.cpp` 里只改了 `n_gpu_layers`，其他字段先保留默认值。

`llama_model_default_params()` 给出的默认配置如下：

```cpp
// src/llama-model.cpp:9068-9085 (llama_model_default_params)
llama_model_params llama_model_default_params() {
    llama_model_params result = {
        /*.devices                     =*/ nullptr,
        /*.tensor_buft_overrides       =*/ nullptr,
        /*.n_gpu_layers                =*/ -1,
        /*.split_mode                  =*/ LLAMA_SPLIT_MODE_LAYER,
        /*.main_gpu                    =*/ 0,
        /*.tensor_split                =*/ nullptr,
        /*.progress_callback           =*/ nullptr,
        /*.progress_callback_user_data =*/ nullptr,
        /*.kv_overrides                =*/ nullptr,
        /*.vocab_only                  =*/ false,
        /*.use_mmap                    =*/ true,
        /*.use_direct_io               =*/ false,
        /*.use_mlock                   =*/ false,
        /*.check_tensors               =*/ false,
        /*.use_extra_bufts             =*/ true,
        /*.no_host                     =*/ false,
```

这些默认值对应 `simple.cpp` 的使用方式：

- `n_gpu_layers = -1`，表示默认不限制层数，后面按模型层数决定
- `split_mode = LLAMA_SPLIT_MODE_LAYER`，表示默认按 layer 维度做设备切分
- `main_gpu = 0`，表示单卡模式下默认用第一个 GPU
- `use_mmap = true`，表示默认优先走 `mmap`
- `use_direct_io = false`、`use_mlock = false`、`check_tensors = false`
- `vocab_only = false`，表示默认要加载权重，不是只读词表
- `progress_callback = nullptr`，表示默认不由调用方接管进度


### 1.2 加载函数

`llama_model_load_from_file()`方法 只负责把文件路径转给 `llama_model_load_from_file_impl()`接口。

```cpp
// src/llama.cpp:1122-1127 (llama_model_load_from_file)
struct llama_model * llama_model_load_from_file(
        const char * path_model,
        struct llama_model_params params) {
    // 普通文件加载没有外部 metadata，也没有已打开的 FILE*
    // splits 先留空，真正发现 split 文件是在 loader 构造阶段
    std::vector<std::string> splits = {};
    return llama_model_load_from_file_impl(nullptr, nullptr, nullptr, path_model, splits, /*file*/ nullptr, params);
}
```

`llama_model_load_from_file_impl()` 中会先检查加载来源。

```cpp
// src/llama.cpp:890-912 (llama_model_load_from_file_impl)
static struct llama_model * llama_model_load_from_file_impl(
        struct gguf_context * metadata,
        llama_model_set_tensor_data_t set_tensor_data,
        void * set_tensor_data_ud,
        const std::string & path_model,
        std::vector<std::string> & splits,
        FILE * file,
        struct llama_model_params params) {
    {
        int n_sources_defined = 0;

        // 三种加载来源只能选一种：
        // 1. 已经构造好的 gguf_context
        // 2. 模型文件路径
        // 3. 已经打开的 FILE*
        if (metadata != nullptr) {
            n_sources_defined++;
        }
        if (!path_model.empty()) {
            n_sources_defined++;
        }
        if (file != nullptr) {
            n_sources_defined++;
        }
        if (n_sources_defined != 1) {
            LLAMA_LOG_ERROR("%s: exactly one out metadata, path_model, and file must be defined\n", __func__);
            return nullptr;
        }
    }
```

这段代码统计三种输入来源。`metadata` 表示外部已经准备好的 `gguf_context`，`path_model` 表示从文件路径读模型，`file` 表示从已经打开的 `FILE *` 读模型。三者只选一个作为模型输入。

然后进入初始化和回调设置。

```cpp
// src/llama.cpp:914-936 (llama_model_load_from_file_impl)
    ggml_time_init();

    // 非 vocab_only 模式后面要加载 tensor，需要至少有一个 backend 可用
    if (!params.vocab_only && ggml_backend_reg_count() == 0) {
        LLAMA_LOG_ERROR("%s: no backends are loaded. hint: use ggml_backend_load() or ggml_backend_load_all() to load a backend before calling this function\n", __func__);
        return nullptr;
    }

    unsigned cur_percentage = 0;
    if (params.progress_callback == NULL) {
        // 调用方没有提供进度回调时，用默认回调在日志里打印加载进度
        params.progress_callback_user_data = &cur_percentage;
        params.progress_callback = [](float progress, void * ctx) {
            unsigned * cur_percentage_p = (unsigned *) ctx;
            unsigned percentage = (unsigned) (100 * progress);
            while (percentage > *cur_percentage_p) {
                *cur_percentage_p = percentage;
                LLAMA_LOG_CONT(".");
                if (percentage >= 100) {
                    LLAMA_LOG_CONT("\n");
                }
            }
            return true;
        };
    }
```

`ggml_time_init()` 目前是空方法。`params.vocab_only == false` 时，函数后面需要进行张量装载，必须有注册后端，否则没有执行张量读写的后端实现，会报错返回。

默认进度回调只有在调用方没有显式传入时才会补上。它把 `progress` 转成百分比，进度前进时输出 `.`，满 100% 时补一个换行。这个回调不负责业务逻辑，只负责给命令行一个可见反馈。


### 1.2.1 模型对象


接下来会先创建 `llama_model` 对象，
```cpp
// src/llama.cpp:938-939 (llama_model_load_from_file_impl)
    // 先创建空的 llama_model，后面的 arch、hparams、vocab、tensor 都会逐步填进去
    llama_model * model = new llama_model(params);
```

`llama_model` 是加载阶段的状态容器。后面的架构信息、超参数、词表、张量、设备列表，都会写进这个对象。

它的构造函数只做初始化：

```cpp
// src/llama-model.cpp:667-669 (llama_model::llama_model)
llama_model::llama_model(const llama_model_params & params) : params(params), pimpl(std::make_unique<impl>()) {
    // 记录是否有 tensor buffer 类型覆盖，后面 load_tensors() 选择 buffer 时会用到
    pimpl->has_tensor_overrides = params.tensor_buft_overrides && params.tensor_buft_overrides[0].pattern;
}
```

把外部传入的 `params` 保存下来，并创建内部实现对象 `pimpl`。`pimpl` 用来放加载过程中逐步填充的内部状态，例如内存映射、buffer 布局、设备分配结果等。

并且`llama_model` 里已经预留好的状态，后面会被逐步写入：

- `devices`：模型实际使用的设备列表
- `get_split_state_ud`：tensor split 时传给 meta device 的上下文
- `t_load_us`、`t_start_us`：加载耗时统计
- `gguf_kv`、`loras`、`tensors_by_name`：元数据、LoRA 和张量索引


### 1.2.2 设备列表

然后再整理设备列表：
```cpp
// src/llama.cpp:941-1089 (llama_model_load_from_file_impl)
    // 组装这个模型可用的设备列表
    if (params.devices) {
        // tensor split 时，把多设备包装成一个 meta device
        if (params.split_mode == LLAMA_SPLIT_MODE_TENSOR) {
            size_t n_devs = 0;
            while (params.devices[n_devs]) {
                n_devs++;
            }
            if (n_devs == 0) {
                LLAMA_LOG_ERROR("%s: LLAMA_SPLIT_MODE_TENSOR needs >= 1 devices\n", __func__);
                return nullptr;
            }
            model->get_split_state_ud.n_devices = n_devs;
            model->get_split_state_ud.model = model;
            model->devices.push_back({
                true, ggml_backend_meta_device(
                params.devices, n_devs, llama_meta_device_get_split_state, &model->get_split_state_ud)
            });
        } else {
            for (ggml_backend_dev_t * dev = params.devices; *dev; ++dev) {
                model->devices.push_back({false, *dev});
            }
        }
    } else {
        // 默认设备选择
        // ...
    }

    if (params.split_mode == LLAMA_SPLIT_MODE_NONE) {
        if (params.main_gpu < 0) {
            model->devices.clear();
        } else {
            if (params.main_gpu >= (int) model->devices.size()) {
                LLAMA_LOG_ERROR("%s: invalid value for main_gpu: %d (available devices: %zu)\n", __func__, params.main_gpu, model->devices.size());
                llama_model_free(model);
                return nullptr;
            }
            llama_device main_gpu = model->devices[params.main_gpu];
            model->devices.clear();
            model->devices.push_back(main_gpu);
        }
    }
```

这一段代码会把真正加载张量时可用的设备罗列。

`params.devices` 不为空时，调用方已经指定了设备集合：

- `LLAMA_SPLIT_MODE_TENSOR` 时，先统计设备数，再用 `ggml_backend_meta_device()` 包装成一个 meta device，后续由它决定张量如何切分
- 其他 split 模式下，直接把每个设备追加到 `model->devices`

`params.devices` 为空时，代码进入默认枚举分支。这里会遍历 `ggml_backend_dev_count()` 返回的所有 backend device，把 GPU、IGPU、RPC server 分开收集，再按规则塞进 `model->devices`。CPU backend 不会进入这个列表，因为它们由其他路径处理。

`params.split_mode == LLAMA_SPLIT_MODE_NONE` 时，`params.main_gpu` 会把候选设备进一步收缩成单个主设备：

- `main_gpu < 0`，清空设备列表，表示不绑定 GPU
- `main_gpu` 越界，直接报错并释放模型
- 其他情况，保留下标对应的那个设备

最后打印设备信息，调用 `llama_model_load()`，并按返回值释放失败的模型。

```cpp
// src/llama.cpp:1091-1100 (llama_model_load_from_file_impl)
    // 到这里设备列表已经确定，先打印实际会参与加载/执行的设备
    for (const auto & dev : model->devices) {
        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(dev.dev, &props);
        LLAMA_LOG_INFO("%s: using device %s (%s) (%s) - %zu MiB free\n", __func__,
                ggml_backend_dev_name(dev.dev), ggml_backend_dev_description(dev.dev),
                props.device_id ? props.device_id : "unknown id",
                props.memory_free / 1024 / 1024);
    }

    // 进入真正的模型加载主流程
    const int status = llama_model_load(metadata, set_tensor_data, set_tensor_data_ud, path_model, splits, file, *model, params);
    GGML_ASSERT(status <= 0);
    if (status < 0) {
        if (status == -1) {
            LLAMA_LOG_ERROR("%s: failed to load model\n", __func__);
        } else if (status == -2) {
            LLAMA_LOG_INFO("%s: cancelled model load\n", __func__);
        }

        llama_model_free(model);
        return nullptr;
    }

    return model;
}
```

设备列表确定后，代码把每个设备的名称、描述和剩余显存打印出来，然后调用 `llama_model_load()`把 GGUF 内容写进 `llama_model` 的函数。

### 1.2.3 GGUF加载
`llama_model_load()` 先构造 `llama_model_loader`加载器，再按顺序读取架构、超参数、词表和统计信息，最后才处理张量。

失败时会进行异常处理，异常分支都会调用`llama_model_free(model)`，避免已经创建的设备和模型对象泄漏，`status` 含义为：
- `0`：成功
- `-1`：异常失败
- `-2`：用户通过进度回调取消


```cpp
// src/llama.cpp:833-888 (llama_model_load)
static int llama_model_load(struct gguf_context * metadata, llama_model_set_tensor_data_t set_tensor_data, void * set_tensor_data_ud,
        const std::string & fname, std::vector<std::string> & splits, FILE * file, llama_model & model, llama_model_params & params) {
    model.t_load_us = 0;
    // time_meas 在作用域结束时把耗时累加到 model.t_load_us
    time_meas tm(model.t_load_us);

    model.t_start_us = tm.t_start_us;

    try {
        // loader 负责读取 GGUF metadata、tensor 目录和 split 文件
        llama_model_loader ml(metadata, set_tensor_data, set_tensor_data_ud, fname, splits, file, params.use_mmap, params.use_direct_io,
            params.check_tensors, params.no_alloc, params.kv_overrides, params.tensor_buft_overrides);

        ml.print_info();

        model.hparams.vocab_only = params.vocab_only;
        model.hparams.no_alloc   = params.no_alloc;

        try {
            // general.architecture -> model.arch
            model.load_arch(ml);
        } catch(const std::exception & e) {
            throw std::runtime_error("error loading model architecture: " + std::string(e.what()));
        }
        try {
            // GGUF 标量 metadata -> gguf_kv，结构参数 -> hparams
            model.load_hparams(ml);
        } catch(const std::exception & e) {
            throw std::runtime_error("error loading model hyperparameters: " + std::string(e.what()));
        }
        if (model.arch == LLM_ARCH_CLIP) {
            throw std::runtime_error("CLIP cannot be used as main model, use it with --mmproj instead");
        }
        try {
            // tokenizer / vocab 相关 metadata -> model.vocab
            model.load_vocab(ml);
        } catch(const std::exception & e) {
            throw std::runtime_error("error loading model vocabulary: " + std::string(e.what()));
        }

        // 统计 tensor 数量和字节数，随后打印模型信息
        model.load_stats(ml);
        model.print_info();

        if (params.vocab_only) {
            LLAMA_LOG_INFO("%s: vocab only - skipping tensors\n", __func__);
            return 0;
        }

        // vocab_only=false 时才真正创建并加载权重 tensor
        if (!model.load_tensors(ml)) {
            return -2;
        }
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading model: %s\n", __func__, err.what());
        return -1;
    }

    return 0;
}
```

`llama_model_load_from_file_impl()` 负责把入口、设备和错误回收处理完，`llama_model_load()` 负责把 GGUF 内容逐层落到 `llama_model`结构体中。

### 1.3 读取器

`llama_model_loader` 负责把 GGUF 元数据、张量目录和分片文件组织成后续可读取的状态。

```cpp
// src/llama-model-loader.h:31-134 (struct llama_model_loader)
struct llama_model_loader {
    struct llama_tensor_weight {
        uint16_t idx;
        size_t offs;
        ggml_tensor * tensor;
        // ...
    };

    std::map<std::string, llama_tensor_weight, weight_name_comparer> weights_map;
    // metadata_ptr 管理从 GGUF 文件读出来的 gguf_context 生命周期
    gguf_context_ptr metadata_ptr;
    // metadata 是后续 get_key()/get_arr()/load_hparams() 访问的入口
    struct gguf_context * metadata;
    // 每个 GGUF 文件都会产生一个 ggml_context，split 文件也会放进来
    std::vector<ggml_context_ptr> contexts;
    // ...
};
```

这几个成员对应后面三类工作：

- `metadata_ptr` / `metadata`：保存 GGUF 元数据
- `contexts`：保存主文件和分片文件的 `ggml_context`
- `weights_map`：保存每个 tensor 名称到文件偏移的映射

`llama_model_loader` 不是单纯“读文件”的工具，它同时负责：

1. 读取 GGUF 元数据
2. 记录所有 tensor 在文件中的位置
3. 处理分片模型
4. 暴露后续 `load_arch()`、`load_hparams()`、`load_vocab()`、`load_tensors()` 需要的查询接口

#### 1.3.1 初始化

构造函数先处理覆盖参数和文件打开方式。

```cpp
// src/llama-model-loader.cpp:517-566 (llama_model_loader::llama_model_loader)
llama_model_loader::llama_model_loader(
        struct gguf_context * meta,
        llama_model_set_tensor_data_t set_tensor_data,
        void * set_tensor_data_ud,
        const std::string & fname,
        std::vector<std::string> & splits,
        FILE * file,
        bool use_mmap,
        bool use_direct_io,
        bool check_tensors,
        bool no_alloc,
        const llama_model_kv_override * param_overrides_p,
        const llama_model_tensor_buft_override * param_tensor_buft_overrides_p)
        : metadata(meta), set_tensor_data(set_tensor_data), set_tensor_data_ud(set_tensor_data_ud) {
    if (param_overrides_p != nullptr) {
        // 把调用方传入的 KV override 建成 map，后面 get_key() 查询时使用
        for (const struct llama_model_kv_override * p = param_overrides_p; p->key[0] != 0; p++) {
            kv_overrides.insert({std::string(p->key), *p});
        }
    }

    // tensor buffer override 不在这里展开，只保存指针给 load_tensors()/create_tensor()
    tensor_buft_overrides = param_tensor_buft_overrides_p;
    // ...
}
```

`kv_overrides` 先把调用方传入的元数据覆盖项收进来，后面 `get_key()` 会优先用这些覆盖值。`tensor_buft_overrides` 则保留给张量 buffer 选择阶段使用。

#### 1.3.2 读取主文件

当 `fname` 不为空时(根据前面传参值，这是模型文件路径，类型是`std::string`)，构造函数会先读主 `GGUF` 文件。

```cpp
// src/llama-model-loader.cpp:571-638 (llama_model_loader::llama_model_loader)
    if (!fname.empty()) {
        struct ggml_context * ctx = NULL;
        struct gguf_init_params params = {
            // 这里只读 GGUF 目录和 metadata，不为 tensor 数据分配内存
            /*.no_alloc = */ true,
            // gguf_init_from_file() 会把 tensor 元信息写到这个 ggml_context
            /*.ctx      = */ &ctx,
        };

        // 读取主 GGUF，metadata_ptr 负责持有 gguf_context
        metadata_ptr.reset(gguf_init_from_file(fname.c_str(), params));
        metadata = metadata_ptr.get();
        if (metadata == nullptr) {
            throw std::runtime_error(format("%s: failed to load model from %s", __func__, fname.c_str()));
        }

        // 先读 architecture，后面要用它构造架构相关的 KV 名称表
        get_key(llm_kv(LLM_KV_GENERAL_ARCHITECTURE), arch_name, false);
        llm_kv = LLM_KV(llm_arch_from_string(arch_name));

        // 重新打开文件句柄，后续真正读 tensor data 时会用到
        files.emplace_back(new llama_file(fname.c_str(), "rb", use_direct_io));
        contexts.emplace_back(ctx);

        // Save tensors data offset of the main file.
        for (ggml_tensor * cur = ggml_get_first_tensor(ctx); cur; cur = ggml_get_next_tensor(ctx, cur)) {
            std::string tensor_name = std::string(cur->name);
            // weights_map 要求 tensor 名称全局唯一，包括后面的 split 文件
            if (weights_map.find(tensor_name) != weights_map.end()) {
                throw std::runtime_error(format("invalid model: tensor '%s' is duplicated", ggml_get_name(cur)));
            }
            n_elements += ggml_nelements(cur);
            n_bytes    += ggml_nbytes(cur);
            // 这里只记录张量在哪个文件、哪个 metadata context 和哪个 ggml_tensor 上
            // 权重数据本身还没有读入内存
            weights_map.emplace(tensor_name, llama_tensor_weight(files.back().get(), 0, metadata, cur));
        }
        // ...
    }
```

这里做了三件事：

- `gguf_init_from_file(..., no_alloc = true)` 只读取元数据，不分配 tensor 内存
- 从 `general.architecture` 读出架构名，后面用它决定模型类型
- 遍历主文件里的每个 tensor，建立 `weights_map`

`weights_map` 的值不是数据本身，而是 `idx`、`offs` 和 `tensor` 元信息。后面真正读权重时，就靠这个表去定位文件中的具体张量块。

#### 1.3.3 处理分片

如果 `LLM_KV_SPLIT_COUNT` 大于 1，模型具备多个分片，需要继续加载其余分片。

```cpp
// src/llama-model-loader.cpp:639-704 (llama_model_loader::llama_model_loader)
        // split count 不存在时保持 0，表示普通单文件模型
        uint16_t n_split = 0;
        get_key(llm_kv(LLM_KV_SPLIT_COUNT), n_split, false);

        if (n_split > 1) {
            // 当前打开的必须是第 0 个 split，否则无法从头建立完整索引
            uint16_t idx = 0;
            const std::string kv_split_no = llm_kv(LLM_KV_SPLIT_NO);
            get_key(kv_split_no, idx);
            if (idx != 0) {
                throw std::runtime_error(format("illegal split file idx: %d (file: %s), model must be loaded with the first split", idx, fname.c_str()));
            }

            // 调用方没有显式传入 split 列表时，根据主文件名推导其它分片路径
            if (splits.empty()) {
                splits = llama_get_list_splits(fname, idx, n_split);
            }

            // metadata 里声明的 split 数量必须和实际路径列表一致
            if (n_split != (uint16_t)splits.size()) {
                throw std::runtime_error(format("invalid split count, given: %zu splits, but expected %d", splits.size(), n_split));
            }

            // 第 0 个 split 已经作为主文件加载过，这里从第 1 个开始补齐
            for (idx = 1; idx < n_split; idx++) {
                const char * fname_split = splits[idx].c_str();
                // 每个 split 都有自己的 GGUF metadata 和 tensor 目录
                gguf_context_ptr ctx_gguf { gguf_init_from_file(fname_split, split_params) };
                // ...
                // 保存文件句柄和 ggml_context，保证后续 tensor data 可以按 split 读取
                files.emplace_back(new llama_file(fname_split, "rb", use_direct_io));
                contexts.emplace_back(ctx);
                // ...
                // 所有 split 的 tensor 都合并到同一个 weights_map
                weights_map.emplace(tensor_name, llama_tensor_weight(files.back().get(), idx, ctx_gguf.get(), cur));
            }
        }
```

分片模型要求先打开第一个 split，再按 `splits` 列出的顺序读后续文件。每个分片都会继续往同一个 `weights_map` 里写条目，所以最后看到的是一张统一的张量索引表，而不是一组彼此独立的文件表。

#### 1.3.4 收尾

```cpp
// src/llama-model-loader.cpp:1100-1140 (llama_model_loader::llama_model_loader)
    // 主 metadata 的 KV 数量
    n_kv      = gguf_get_n_kv(metadata);
    // 所有 split 合并后的 tensor 数量
    n_tensors = weights_map.size();

    // GGUF 文件版本，用于日志和兼容性判断
    fver = (enum llama_fver) gguf_get_version(metadata);

    LLAMA_LOG_INFO("%s: loaded meta data with %d key-value pairs and %d tensors from %s (version %s)\n",
            __func__, n_kv, n_tensors, fname.empty() ? "(file*)" : fname.c_str(), llama_file_version_name(fver));

    // ...
    // 保存读取策略，load_tensors() 读取 tensor data 时继续使用
    this->use_mmap = use_mmap;
    this->use_direct_io = use_direct_io;
    this->check_tensors = check_tensors;
    this->no_alloc = no_alloc;
}
```

构造函数最后会整理统计信息，并把 `use_mmap`、`use_direct_io`、`check_tensors`、`no_alloc` 这些开关写回对象。后续 `load_tensors()` 会直接读这些状态。

`llama_model_loader` 后面的用途也很明确：

- `get_arch()` 给 `load_arch()` 用
- `get_key()` / `get_arr()` 给 `load_hparams()` 和 `load_vocab()` 用
- `get_weight()` / `require_weight()` 给 `load_tensors()` 找张量位置

这个对象把“文件里有什么”和“后面怎么读”连起来了。

### 1.4 使用读取器加载

在[1.2.3 GGUF加载](#123-gguf加载)中，可以看到模型的架构/超参数/词表/张量都使用[1.3 读取器](#13-读取器)来进行读取。

#### 1.4.1 架构

模型架构数据使用`void llama_model::load_arch(llama_model_loader & ml)`接口读取，他从读取器中返回已经解析好的结果进行取值:
```cpp
// src/llama-model.cpp:681-689 (llama_model::load_arch)
void llama_model::load_arch(llama_model_loader & ml) {
    // 数据来源：loader.llm_kv.arch
    // 数据落点：model.arch
    arch = ml.get_arch();
    if (arch == LLM_ARCH_UNKNOWN) {
        throw std::runtime_error("unknown model architecture: '" + ml.get_arch_name() + "'");
    }
    // tensor split 模式要求架构支持按 tensor 切分
    // ...
}
```
可以在[1.3.2 读取主文件](#132-读取主文件)看到，`arch` 读取的代码：`get_key()` 从 `metadata` 里读出字符串，保存到 `loader.arch_name`，同时根据架构名转成架构名，存储在`llm_kv.arch`中(直接被`enum llm_arch llama_model_loader::get_arch() const`接口访问)。

```cpp
// src/llama-model-loader.cpp:551-552 (llama_model_loader::llama_model_loader)
// general.architecture -> arch_name
get_key(llm_kv(LLM_KV_GENERAL_ARCHITECTURE), arch_name, false);

// arch_name -> LLM_KV helper，里面带有 llm_kv.arch
llm_kv = LLM_KV(llm_arch_from_string(arch_name));
```

#### 1.4.2 超参数

超参数同理，数据来自 `ml.metadata`，在[1.3.2 读取主文件](#132-读取主文件)读取时已经解析到 `metadata` 里，随后`void llama_model::load_hparams(llama_model_loader & ml)` 通过 `ml.get_key()` 逐个读取需要的参数: 

- 枚举全部非数组 metadata，复制成 `model.gguf_kv`
- 通过 `ml.get_key()` 按 key 读取推理需要的结构参数，写进 `model.hparams`

```cpp
// src/llama-model.cpp:691-724 (llama_model::load_hparams)
void llama_model::load_hparams(llama_model_loader & ml) {
    const gguf_context * ctx = ml.metadata;

    // 先把 GGUF 里的标量 metadata 复制成字符串 map，供外部查询
    for (int i = 0; i < gguf_get_n_kv(ctx); i++) {
        gguf_type type = gguf_get_kv_type(ctx, i);
        // tokenizer tokens、merges 这类数组不放进 model.gguf_kv
        if (type == GGUF_TYPE_ARRAY) {
            continue;
        }
        const char * name = gguf_get_key(ctx, i);
        const std::string value = gguf_kv_to_str(ctx, i);
        gguf_kv.emplace(name, value);
    }

    // 数据来源：GGUF metadata key
    // 数据落点：model.hparams
    ml.get_key(LLM_KV_CONTEXT_LENGTH, hparams.n_ctx_train);
    ml.get_key(LLM_KV_EMBEDDING_LENGTH, hparams.n_embd);
    ml.get_key(LLM_KV_BLOCK_COUNT, hparams.n_layer);
    // ...
}
```

这一步拿到的是模型结构参数，不是权重本身。典型字段包括上下文长度、embedding 维度、层数、head 数、FFN 维度、RoPE 参数、MoE 参数等。后面的 `load_tensors()` 会用这些参数决定 tensor 的形状。

#### 1.4.3 词表

词表也来自 `ml.metadata`，但它不只读标量 KV，还会读 GGUF array。入口仍然在 `llama_model::load_vocab()`，它根据 `arch` 构造 KV 命名 helper，然后转给 `llama_vocab::load()`。

```cpp
// src/llama-model.cpp:2948-2952 (llama_model::load_vocab)
void llama_model::load_vocab(llama_model_loader & ml) {
    // 不同架构的 tokenizer/vocab key 名称可能不同，先构造架构相关 KV helper
    const auto kv = LLM_KV(arch);
    // 具体 token 表、special token、merge/rank 等内容由 llama_vocab::load() 处理
    vocab.load(ml, kv);
}
```

`llama_vocab::load()` 的第一步是读取 tokenizer 类型、pre-tokenizer 类型和 token type 数量。这些是普通读取器元数据 key。

```cpp
// src/llama-vocab.cpp:1749-1760 (llama_vocab::impl::load)
void llama_vocab::impl::load(llama_model_loader & ml, const LLM_KV & kv) {
    struct gguf_context * ctx = ml.metadata;

    // 数据来源：GGUF tokenizer metadata
    // 数据落点：llama_vocab::impl 的 tokenizer_model / tokenizer_pre / n_token_types
    ml.get_key(LLM_KV_TOKENIZER_MODEL, tokenizer_model);
    ml.get_key(LLM_KV_TOKENIZER_PRE,   tokenizer_pre, false);

    ml.get_key(LLM_KV_TOKENIZER_TOKEN_TYPE_COUNT, n_token_types, false);
```

随后在`gguf_get_arr_str()` 逐个取 token 文本，`scores`、`toktypes` 这类数组再补充 score 和 token attribute，最后落到 `id_to_token` 和 `token_to_id`。

```cpp
// src/llama-vocab.cpp:2224-2263 (llama_vocab::impl::load)
id_to_token.resize(n_tokens);

for (uint32_t i = 0; i < n_tokens; i++) {
    // 数据来源：GGUF tokenizer token array
    std::string word = gguf_get_arr_str(ctx, token_idx, i);

    token_to_id[word] = i;
    max_token_len = std::max(max_token_len, (int) word.size());

    auto & token_data = id_to_token[i];
    token_data.text  = std::move(word);
    token_data.score = scores ? scores[i] : 0.0f;
    token_data.attr  = LLAMA_TOKEN_ATTR_NORMAL;

    if (toktypes) {
        switch(toktypes[i]) {
            case LLAMA_TOKEN_TYPE_UNKNOWN:      token_data.attr = LLAMA_TOKEN_ATTR_UNKNOWN;      break;
            case LLAMA_TOKEN_TYPE_UNUSED:       token_data.attr = LLAMA_TOKEN_ATTR_UNUSED;       break;
            case LLAMA_TOKEN_TYPE_NORMAL:       token_data.attr = LLAMA_TOKEN_ATTR_NORMAL;       break;
            case LLAMA_TOKEN_TYPE_CONTROL:      token_data.attr = LLAMA_TOKEN_ATTR_CONTROL;      break;
            case LLAMA_TOKEN_TYPE_USER_DEFINED: token_data.attr = LLAMA_TOKEN_ATTR_USER_DEFINED; break;
            case LLAMA_TOKEN_TYPE_BYTE:         token_data.attr = LLAMA_TOKEN_ATTR_BYTE;         break;
            case LLAMA_TOKEN_TYPE_UNDEFINED:    token_data.attr = LLAMA_TOKEN_ATTR_UNDEFINED;    break;
            default:                            token_data.attr = LLAMA_TOKEN_ATTR_UNDEFINED;    break;
        }
    }
}
```

这里把词表保存在了 `model.vocab` 内部的 `tokenizer_model`、`tokenizer_pre`、`id_to_token`、`token_to_id`、`special token id`、`BPE merge/rank`、`cache_token_to_piece、cache_special_token` 等属性中，分别表示：分词器类型、预处理方式、`token_id`到文本的映射表、文本到`token_id`的映射表、特殊 `token` 编号、子词合并规则和合并优先级表、最长 token 的长度、token 到字符串的缓存。注意这里的词表是映射关系，`embedding`层在[1.4.4 权重](#144-权重)中解释到，也是使用`mmap`机制读取

#### 1.4.4 权重

在加载器 `llama_model_loader` 的构造阶段已经遍历 GGUF tensor 目录，把每个张量的文件位置和元信息放进 `weights_map` 表中。接下来外层的 `llama_model_load()` 会继续调用 `model.load_tensors(ml)`，根据架构和超参数创建 `ggml_tensor`，最后通过 `ml.load_all_data()` 从文件或 mmap 把数据放进 tensor buffer 中。

其中，`weights_map` 是权重读取的索引入口，当按照 tensor 名字查找时，会走 `get_weight()` / `require_weight()`方法读取，代码如下:

```cpp
// src/llama-model-loader.cpp:829-843 (llama_model_loader::get_weight / require_weight)
const llama_model_loader::llama_tensor_weight * llama_model_loader::get_weight(const char * name) const {
    auto pos = weights_map.find(name);
    if (pos != weights_map.end()) {
        return &pos->second;
    }

    return nullptr;
}

const llama_model_loader::llama_tensor_weight & llama_model_loader::require_weight(const char * name) const {
    const llama_tensor_weight * weight = get_weight(name);
    if (!weight) {
        throw std::runtime_error(format("%s: tensor '%s' not found", __func__, name));
    }
    return *weight;
}
```

`load_tensors()` 先根据 `params`、`devices` 和 `hparams` 决定设备和 buffer 类型。这里还没有读权重数据，只是在准备 tensor 应该放到哪里。

```cpp
// src/llama-model.cpp:2954-3016 (llama_model::load_tensors)
bool llama_model::load_tensors(llama_model_loader & ml) {
    // 读取模型加载参数，决定 tensor 怎么分配到设备和 buffer
    const auto & split_mode   = params.split_mode;
    const auto & tensor_split = params.tensor_split;
    const int n_layer      = hparams.n_layer;
    const int n_gpu_layers = this->n_gpu_layers();

    // 先构造 CPU buffer 类型列表，作为基础和 fallback
    pimpl->cpu_buft_list = make_cpu_buft_list(devices, params.use_extra_bufts, params.no_host);
    // ...
    // i_gpu_start 之前的层留在 CPU，之后的层按策略放到 GPU/设备
    const int i_gpu_start = std::max(int(hparams.n_layer) + 1 - n_gpu_layers, 0);
    // ...
}
```

然后继续创建 tensor：

```cpp
// src/llama-model.cpp:3046-3172 (llama_model::load_tensors)
bool llama_model::load_tensors(llama_model_loader & ml) {
    // ...
    // create_tensor 根据名称、形状和 flags 创建/绑定 tensor
    // 具体权重位置由 loader 前面建立的 tensor 索引提供
    auto create_tensor = [&](const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags) -> ggml_tensor * {
        // 普通层 tensor 使用对应 layer 的 buffer list；非 layer tensor 走输入/输出/CPU buffer
        const buft_list_t * buft_list_layer = tn.bid == -1 ? nullptr : pimpl->dev_layer.at(tn.bid).buft_list;
        return ml.create_tensor(
            hparams, &pimpl->cpu_buft_list, pimpl->dev_input.buft_list, pimpl->dev_output.buft_list, buft_list_layer,
            tn, ne, flags);
    };

    // 每一层的权重指针会放进 model.layers
    layers.resize(n_layer);

    // 根据 arch 生成 tensor 命名规则，例如 blk.%d.attn_q.weight 这一类名字
    const auto tn = LLM_TN(arch);

    // token embedding 是必须存在的输入权重
    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);
    // output 在部分模型中可以缺省，所以标记为 TENSOR_NOT_REQUIRED
    output   = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), {n_embd, n_vocab}, TENSOR_NOT_REQUIRED);
    // ...
}
```

这部分代码包括了多个架构，根据架构不同创建的方式也不同:
```cpp
// src/llama-model.cpp:3108-7761 (llama_model::load_tensors)
bool llama_model::load_tensors(llama_model_loader & ml) {
    // ...
    switch (arch) {
        case LLM_ARCH_LLAMA:
        case LLM_ARCH_REFACT:
        case LLM_ARCH_MINICPM:
        case LLM_ARCH_GRANITE:
        case LLM_ARCH_GRANITE_MOE:
        case LLM_ARCH_MISTRAL3:
        case LLM_ARCH_LLAMA_EMBED:
            {
                //...
            } break;
        case LLM_ARCH_LLADA:
            {
                //...
            } break;
        // ...
```

模型各个结构在这里创建，例如`layers`、`tok_embed`、`output等`就是在这里创建出来的。`hparams.n_layer` 已经在 `load_hparams()` 中从 GGUF metadata 读出，`load_tensors()` 根据这个层数扩展 `model.layers`，然后在各个架构分支里给每层填入 attention、FFN、norm 等 tensor 指针。

```cpp
// src/llama-model.cpp:3129-3140 (llama_model::load_tensors)
for (int i = 0; i < n_layer; ++i) {
    auto & layer = layers[i];

    layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);

    create_tensor_qkv(layer, i, n_embd, n_embd_head_k * n_head, n_embd_k_gqa, n_embd_v_gqa, 0);
    layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_k * n_head, n_embd}, 0);

    layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, 0);
    // ...
}
```

`ml.create_tensor()` 会用 tensor 名称去 loader 的索引里找 metadata，再在对应 buffer 类型的 `ggml_context` 里创建实际 tensor。之后 `load_tensors()` 会准备 mmap 内存映射、分配 buffer，并调用 `ml.load_all_data()` 读取数据。

其中`mmap` 的准备发生在 `ml.init_mappings()`。它会给每个 GGUF 文件创建一个 `llama_mmap` 对象，并把映射对象保存到 `ml.mappings`。

```cpp
// src/llama-model.cpp:7903-7904 (llama_model::load_tensors)
ml.init_mappings(true, use_mlock ? &pimpl->mlock_mmaps : nullptr);
pimpl->mappings.reserve(ml.mappings.size());

// src/llama-model-loader.cpp:1326-1349 (llama_model_loader::init_mappings)
void llama_model_loader::init_mappings(bool prefetch, llama_mlocks * mlock_mmaps) {
    if (use_mmap) {
        mappings.reserve(files.size());
        mmaps_used.reserve(files.size());

        for (const auto & file : files) {
            std::unique_ptr<llama_mmap> mapping = std::make_unique<llama_mmap>(file.get(), prefetch ? -1 : 0, is_numa);
            mmaps_used.emplace_back(mapping->size(), 0);

            if (mlock_mmaps) {
                std::unique_ptr<llama_mlock> mlock_mmap(new llama_mlock());
                mlock_mmap->init(mapping->addr());
                mlock_mmaps->emplace_back(std::move(mlock_mmap));
            }

            mappings.emplace_back(std::move(mapping));
        }
    }
}
```

真正调用系统 mmap 的位置在 `llama_mmap` 内部。这里把整个 GGUF 文件映射到进程虚拟地址空间，返回的 `addr` 是映射起点。

```cpp
// src/llama-mmap.cpp:433-454 (llama_mmap::impl)
impl(struct llama_file * file, size_t prefetch, bool numa) {
    size = file->size();
    int fd = file->file_id();
    int flags = MAP_SHARED;

    if (prefetch) {
        flags |= MAP_POPULATE;
    }

    addr = mmap(NULL, file->size(), PROT_READ, flags, fd, 0);
    if (addr == MAP_FAILED) {
        throw std::runtime_error(format("mmap failed: %s", strerror(errno)));
    }

    if (prefetch > 0) {
        posix_madvise(addr, std::min(file->size(), prefetch), POSIX_MADV_WILLNEED);
    }
}
```

`MAP_POPULATE` 和 `POSIX_MADV_WILLNEED` 只是提示系统尽量预取页面。核心仍然是 `mmap()` 建立文件到虚拟地址的映射，不是手动把整个权重文件读进普通内存。

```cpp
// src/llama-model.cpp:8021-8030 (llama_model::load_tensors)
if (ml.no_alloc) {
    return true;
}

// load tensor data
for (auto & [ctx, buf_map] : ctx_buf_maps) {
    if (!ml.load_all_data(ctx, buf_map, use_mlock ? &pimpl->mlock_mmaps : NULL, params.progress_callback, params.progress_callback_user_data)) {
        return false;
    }
}
```

`load_all_data()` 会按 tensor 名字从 `weights_map` 找到 `weight->idx` 和 `weight->offs`：`idx` 表示第几个 GGUF 文件或 split，`offs` 表示 tensor 数据在该文件里的偏移。mmap 模式下，它不是调用 `read()` 读出数据，而是用 `mapping->addr() + weight->offs` 算出这段权重在映射区里的地址。

```cpp
// src/llama-model-loader.cpp:1515-1561 (llama_model_loader::load_all_data)
for (struct ggml_tensor * cur = ggml_get_first_tensor(ctx); cur != NULL; cur = ggml_get_next_tensor(ctx, cur)) {
    // 数据来源索引：weights_map[ggml_get_name(cur)]
    const auto * weight = get_weight(ggml_get_name(cur));
    if (weight == nullptr) {
        continue;
    }

    size_t n_size = ggml_nbytes(cur);

    if (use_mmap) {
        // mmap 模式：从第 weight->idx 个 mapping 的 weight->offs 偏移得到 tensor 数据地址
        const auto & mapping = mappings.at(weight->idx);
        ggml_backend_buffer_t buf_mmap = bufs.count(weight->idx) ? bufs.at(weight->idx) : nullptr;
        uint8_t * data = (uint8_t *) mapping->addr() + weight->offs;

        if (buf_mmap && cur->data == nullptr) {
            // 后端支持 host pointer buffer 时，直接把 tensor 绑定到 mmap 地址
            ggml_backend_tensor_alloc(buf_mmap, cur, data);
        } else {
            // 否则把 mmap 地址里的数据写入已有 backend tensor
            ggml_backend_tensor_set(cur, data, 0, n_size);
        }
    } else {
        // 非 mmap 模式：从第 weight->idx 个文件 seek 到 weight->offs 后读取
        const auto & file = files.at(weight->idx);
        // ...
    }
}
```

所以 `mmap` 模式下的关键是 `mapping->addr() + weight->offs`。这不是显式 `read()`，而是拿到文件映射后的虚拟地址。实际物理内存通常由操作系统在访问页面时按需调入。

而非 mmap 模式会直接从文件读出字节，再写入 backend tensor：

```cpp
else {
    // 非 mmap 模式：从第 weight->idx 个文件 seek 到 weight->offs 后读取
    // src/llama-model-loader.cpp:1621-1626 (llama_model_loader::load_all_data)
    read_buf.resize(n_size);
    file->seek(weight->offs, SEEK_SET);
    file->read_raw(read_buf.data(), n_size);
    ggml_backend_tensor_set(cur, read_buf.data(), 0, n_size);
}
```


### 1.5 结果

加载完成后，`llama_model` 里有的不是计算图，而是：

- `arch`
- `hparams`
- `vocab`
- `layers`
- `tok_embd`、`output_norm`、`output`
- `devices`
- `gguf_kv`

其中 `layers` 是 `load_tensors()` 中根据 `hparams.n_layer` 创建的每层权重容器。每个 `layers[i]` 保存第 `i` 层的 attention、FFN、norm 等 tensor 指针，不是 GGUF metadata 直接读出来的独立字段。

### 1.6 加载流程图

整体流程大致如下：

```text
examples/simple/simple.cpp
  |
  | llama_model_load_from_file(model_path, model_params)
  v
src/llama.cpp
  llama_model_load_from_file()
    |
    | 准备 splits，转入内部实现
    v
  llama_model_load_from_file_impl()
    |
    | 校验输入来源：metadata / path_model / FILE*
    | 创建 llama_model
    | 整理 model->devices
    v
  llama_model_load()
    |
    | 构造 llama_model_loader
    v
src/llama-model-loader.cpp
  llama_model_loader::llama_model_loader()
    |
    | gguf_init_from_file()
    | 读取 GGUF metadata -> ml.metadata
    | 遍历 tensor 目录 -> weights_map
    | 处理 split 文件 -> 合并到同一个 weights_map
    v
src/llama-model.cpp
  llama_model::load_arch()
    | general.architecture -> model.arch
    v
  llama_model::load_hparams()
    | GGUF KV -> model.gguf_kv / model.hparams
    v
  llama_model::load_vocab()
    | tokenizer KV 和 array -> model.vocab
    v
  llama_model::load_tensors()
    |
    | hparams.n_layer -> model.layers
    | weights_map + tensor 命名规则 -> ggml_tensor 指针
    | init_mappings() -> mmap 映射
    | load_all_data() -> 绑定 mmap 地址或读取文件数据
    v
llama_model
  arch / hparams / vocab / layers / tensor 指针 / devices / gguf_kv
```

### 1.7 小结

`llama_model_load_from_file()` 这一条线可以直接记成：

- `GGUF` 提供文件和目录
- `llama_model_loader` 负责读取和索引
- `llama_model` 保存架构、超参数、词表和 tensor 句柄
- `load_tensors()` 负责真正把权重读取到指定层
