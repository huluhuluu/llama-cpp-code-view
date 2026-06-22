---
title: "llama.cpp 源码阅读笔记"
date: 2026-04-23T00:00:00+00:00
lastmod: 2026-05-21T00:00:00+08:00
draft: true
description: "整理 llama.cpp 的模型加载、模型结构、decode、batching、后端运行时与 Android 端侧部署源码笔记"
slug: "llama-cpp-code-view"
tags: ["llama.cpp", "ggml", "llm"]
categories: ["llama.cpp"]
build:
  list: never

comments: true
math: true
---
# llama-cpp-code-view

本 tutorial 整理 `llama.cpp` 源码阅读笔记，代码基线对应 [`ggml-org/llama.cpp@30dce2c`](https://github.com/ggml-org/llama.cpp/tree/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba)。

## 1. 总览

| 阶段 | 内容 | 文章数 |
|------|------|--------|
| 环境配置 | Android 交叉编译、推送、设备运行 | 1 篇 |
| 源码导读 | 仓库地图、对象模型、阅读顺序 | 2 篇 |
| 模型系统 | GGUF、模型加载、模型结构组织 | 2 篇 |
| 推理执行 | `llama_decode()`、batching、后端运行时、HTP 算子 profile | 4 篇 |

---

## 2. 环境配置

搭建 Android 端侧构建、安装和设备运行链路。

| 文章 | 说明 | 状态 |
|------|------|------|
| [Android 端侧构建与部署](blog/llama-setup-android/index.md) | 记录 `Android NDK` 交叉编译、推送与设备运行方式 | ✅ 完成 |

---

## 3. 源码导读

先建立 `llama.cpp` 的整体代码地图，再继续看模型加载、运行时和端侧部署。

| 文章 | 说明 | 状态 |
|------|------|------|
| [源码速读与阅读顺序](blog/llama-intro/index.md) | 建立 `include`、`src`、`common`、`tools`、`ggml` 的整体代码地图 | ✅ 完成 |
| [核心对象](blog/llama-core-objects/index.md) | 对照代码梳理 `llama_model`、`llama_context`、`llama_batch`、`llama_decode()` 和 `llama_sampler_sample()` | 🚧 TODO |

---

## 4. 模型系统

先看 `GGUF`、模型加载和模型结构，再进入运行时执行链路。

| 文章 | 说明 | 状态 |
|------|------|------|
| [模型加载与 GGUF](blog/llama-model-loading/index.md) | 梳理 `GGUF`、`llama_model_load_from_file()`、权重落位 | ✅ 完成 |
| [模型结构组织](blog/llama-model-organization/index.md) | 分析 `llama_model`、`llama_layer`、`llm_arch`、`src/models/*.cpp` | 🚧 WIP |

---

## 5. 推理执行

梳理一次推理请求在 runtime 里如何完成 batch 拆分、构图、调度和后端执行。

| 文章 | 说明 | 状态 |
|------|------|------|
| [`llama_decode()` 主流程](blog/llama-decode/index.md) | 追踪 batch 规范化、`ubatch`、构图与输出回收 | 🚧 WIP |
| [batching 与 continuous batching](blog/llama-batching/index.md) | 解释 `llama_batch`、`llama_ubatch` 和 `llama-server` 调度关系 | 🚧 WIP |
| [后端选择与运行时执行](blog/llama-backend-runtime/index.md) | 分析设备选择、权重分配、scheduler 切图与底层执行 | 🚧 WIP |
| [Qualcomm HTP 算子 profile 记录](blog/llama-htp-op-profile/index.md) | 记录 `test-backend-ops perf`、HTP profile、repack 计时与 ADB 调试命令 | 🚧 WIP |

---

## 6. 相关链接

- **llama.cpp 官方仓库**：[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)
- **当前代码基线**：[`30dce2c`](https://github.com/ggml-org/llama.cpp/tree/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba)
