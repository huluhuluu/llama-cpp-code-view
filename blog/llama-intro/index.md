---
title: "llama.cpp simple.cpp 流程"
date: 2026-04-23T00:00:00+00:00
lastmod: 2026-05-21T00:00:00+08:00
draft: false
description: "通过 examples/simple/simple.cpp 梳理 llama.cpp 最小推理流程"
slug: "llama-cpp-intro"
tags: ["llama.cpp", "ggml", "code-view"]
categories: ["llama.cpp"]

comments: true
math: true
---

# llama.cpp simple.cpp 流程

- [llama.cpp simple.cpp 流程](#llamacpp-simplecpp-流程)
  - [1. 主线](#1-主线)
    - [1.1 入口](#11-入口)
    - [1.2 后端](#12-后端)
    - [1.3 模型](#13-模型)
    - [1.4 分词](#14-分词)
    - [1.5 上下文](#15-上下文)
    - [1.6 采样器](#16-采样器)
    - [1.7 生成](#17-生成)
    - [1.8 结束](#18-结束)

本文通过 `examples/simple/simple.cpp` 梳理 `llama.cpp` 的最小推理流程，代码基线是 [`ggml-org/llama.cpp@30dce2c`](https://github.com/ggml-org/llama.cpp/tree/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba)。

`llama.cpp` 的核心对象是：

- `llama_model` 管静态权重：从 GGUF 文件加载，保存模型架构、超参数、`vocab` 和权重 tensor，描述的是“模型本身”，生命周期通常比一次推理请求长。
- `llama_context` 管运行时状态：包括 `KV cache`、输出 `logits`、调度信息和 `perf` 统计等推理过程中的状态。
- `llama_batch` 管一次输入：把一组输入 token 封成一次 `decode` 需要的 batch。
- `llama_decode()` 管执行：负责把 batch 里的 token 喂进模型，完成当前一步的前向计算。
- `llama_sampler_sample()` 管下一个 token：把 `logits` 变成最终 token，支持 greedy、top-k、top-p、温度等策略。

## 3. 源码导读

先建立 `llama.cpp` 的整体代码地图，再继续看模型加载、运行时和端侧部署。

| 文章 | 说明 | 状态 |
|------|------|------|
| [源码速读与阅读顺序](blog/llama-intro/index.md) | 建立 `include`、`src`、`common`、`tools`、`ggml` 的整体代码地图 | ✅ 完成 |
| [核心对象](blog/llama-core-objects/index.md) | 对照代码梳理 `llama_model`、`llama_context`、`llama_batch`、`llama_decode()` 和 `llama_sampler_sample()` | 🚧 TODO |
| [模型加载与 GGUF](blog/llama-model-loading/index.md) | 梳理 `GGUF`、`llama_model_load_from_file()` 与权重落位 | 🚧 WIP |
| [模型结构组织](blog/llama-model-organization/index.md) | 分析 `llama_model`、`llama_layer`、`llm_arch` 与 `src/models/*.cpp` | 🚧 WIP |

## 1. 主线

`simple.cpp` 的流程很短，按代码顺序就是：

| 阶段 | 代码入口 | 作用 |
|------|----------|------|
| 后端 | `ggml_backend_load_all()` | 加载当前可用的动态后端 |
| 模型 | `llama_model_load_from_file()` | 从 GGUF 文件加载 `llama_model` |
| 分词 | `llama_model_get_vocab()`、`llama_tokenize()` | 把 prompt 转成 token |
| 上下文 | `llama_init_from_model()` | 创建一次推理会话 |
| 采样器 | `llama_sampler_chain_init()` | 创建 token 选择策略 |
| 提示词 | `llama_batch_get_one()`、`llama_decode()` | 把 prompt 写进上下文 |
| 生成 | `llama_sampler_sample()`、`llama_decode()` | 每轮采样一个 token，再继续 decode |
| 结束 | `llama_sampler_free()`、`llama_free()`、`llama_model_free()` | 释放资源 |

### 1.1 入口
`simple.cpp` 的 `main()` 里先解析命令行参数，拿到模型路径、prompt 和生成参数等
```cpp
// examples/simple/simple.cpp:14-78
int main(int argc, char ** argv) {
    // ...
    // parse command line arguments

    {
        int i = 1;
        for (; i < argc; i++) {
            if (strcmp(argv[i], "-m") == 0) {
                if (i + 1 < argc) {
                    model_path = argv[++i];
                } else {
                    print_usage(argc, argv);
                    return 1;
                }
            } else if (strcmp(argv[i], "-n") == 0) {
                if (i + 1 < argc) {
                    try {
                        n_predict = std::stoi(argv[++i]);
                    } catch (...) {
                        print_usage(argc, argv);
                        return 1;
                    }
                } else {
                    print_usage(argc, argv);
                    return 1;
                }
            } else if (strcmp(argv[i], "-ngl") == 0) {
                if (i + 1 < argc) {
                    try {
                        ngl = std::stoi(argv[++i]);
                    } catch (...) {
                        print_usage(argc, argv);
                        return 1;
                    }
                } else {
                    print_usage(argc, argv);
                    return 1;
                }
            } else {
                // prompt starts here
                break;
            }
        }
        if (model_path.empty()) {
            print_usage(argc, argv);
            return 1;
        }
        if (i < argc) {
            prompt = argv[i++];
            for (; i < argc; i++) {
                prompt += " ";
                prompt += argv[i];
            }
        }
    }
    // ...
}
```

### 1.2 后端

`simple.cpp` 会先把当前编译进来的后端注册进来，后面模型权重存放和图执行都依赖这一步：

```cpp
// examples/simple/simple.cpp:80-83
int main(int argc, char ** argv) {
    // ...
    // load dynamic backends
    ggml_backend_load_all();
    // ...
}
```

### 1.3 模型

接着进行模型加载，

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

这里拿到的是 `llama_model`对象，即从 GGUF 加载出来的静态模型对象。它还不是运行时会话，是模型权重和元数据的容器。

### 1.4 分词

接着取`vocab`词表：

```cpp
// examples/simple/simple.cpp:96
int main(int argc, char ** argv) {
    // ...
    const llama_vocab * vocab = llama_model_get_vocab(model);
    // ...
}
```

再把输入的 `prompt` 转成 `token id`(实际是int类型)：

```cpp
// examples/simple/simple.cpp:99-104
int main(int argc, char ** argv) {
    // ...
    const int n_prompt = -llama_tokenize(vocab, prompt.c_str(), prompt.size(), NULL, 0, true, true);

    std::vector<llama_token> prompt_tokens(n_prompt);
    if (llama_tokenize(vocab, prompt.c_str(), prompt.size(), prompt_tokens.data(), prompt_tokens.size(), true, true) < 0) {
        // ...
    }
    // ...
}
// include/llama.h:69
typedef int32_t llama_token;
```
这里的分词会返回分词后`token`的数量，共进行两次，第一次是为了获取分词数量，第二次才是真正把 `prompt` 转成 `token id`存储到容器里。

### 1.5 上下文

随后创建上下文环境，用于后面执行模型推理：

```cpp
// examples/simple/simple.cpp:111-119
int main(int argc, char ** argv) {
    // ...
    llama_context_params ctx_params = llama_context_default_params();
    // ...
    llama_context * ctx = llama_init_from_model(model, ctx_params);
    // ...
}
```

`llama_model` 是静态模型，`llama_context` 才是推理会话，KV cache、输出缓存和执行状态都挂在 context 上。

### 1.6 采样器

推理的主体还需要采样器来采样结果`token`，对应采样器的创建代码是：

```cpp
// examples/simple/simple.cpp:128-132
int main(int argc, char ** argv) {
    // ...
    auto sparams = llama_sampler_chain_default_params();
    sparams.no_perf = false;
    llama_sampler * smpl = llama_sampler_chain_init(sparams);

    llama_sampler_chain_add(smpl, llama_sampler_init_greedy());
    // ...
}
```

`simple.cpp` 用的是贪心解码策略，所以每轮都取最高概率 token。

### 1.7 生成

进入生成流程前，分词后的`token_ids`会先打包成 `llama_batch`对象：

```cpp
// examples/simple/simple.cpp:149
int main(int argc, char ** argv) {
    // ...
    llama_batch batch = llama_batch_get_one(prompt_tokens.data(), prompt_tokens.size());
    // ...
}
```
如果模型带 encoder，代码会先走 `llama_encode(ctx, batch)`接口，再构造 decoder 起始 token，接着进入生成的主循环核心：

```cpp
// examples/simple/simple.cpp:171-200
int main(int argc, char ** argv) {
    // ...
    for (int n_pos = 0; n_pos + batch.n_tokens < n_prompt + n_predict; ) {
        if (llama_decode(ctx, batch)) {
            return 1;
        }

        new_token_id = llama_sampler_sample(smpl, ctx, -1);

        if (llama_vocab_is_eog(vocab, new_token_id)) {
            break;
        }

        batch = llama_batch_get_one(&new_token_id, 1);
    }
    // ...
}
```

每一轮都做四件事：

1. `llm_deocde` 执行当前 batch
2. 从 logits 采样一个 token
3. 判断是否结束
4. 把新 token 包成下一轮 batch

### 1.8 结束

执行完成后释放资源：

```cpp
// examples/simple/simple.cpp:218-220
int main(int argc, char ** argv) {
    // ...
    llama_sampler_free(smpl);
    llama_free(ctx);
    llama_model_free(model);

    return 0;
}
```
