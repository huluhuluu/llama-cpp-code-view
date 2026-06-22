---
title: "llama.cpp Android 端侧构建与部署"
date: 2026-04-23T00:00:00+00:00
lastmod: 2026-05-21T00:00:00+08:00
draft: false
description: "记录 llama.cpp 在 Android 端的 NDK 交叉编译、安装、推送与设备侧运行命令"
slug: "llama-cpp-android-setup"
tags: ["llama.cpp", "android", "deployment"]
categories: ["llama.cpp"]

comments: true
math: true
---

# llama.cpp Android 端侧构建与部署

- [llama.cpp Android 端侧构建与部署](#llamacpp-android-端侧构建与部署)
	- [1. Android 交叉编译环境](#1-android-交叉编译环境)
	- [2. 交叉编译 llama.cpp](#2-交叉编译-llamacpp)
	- [3. 推送到adb设备](#3-推送到adb设备)
	- [4. 设备侧运行](#4-设备侧运行)
	- [5. 其它测试](#5-其它测试)

本文记录 `llama.cpp` 在 Android 端的最小构建、安装、推送和设备侧运行链路，代码基线：[`ggml-org/llama.cpp@30dce2c`](https://github.com/ggml-org/llama.cpp/tree/30dce2cf29d16d194f46a9a633ccbc3d36ce24ba)。

本篇按“构建产物能跑到最小示例”为主线对照代码和命令：

| 阶段 | 对照位置 | 重点 |
|------|----------|------|
| 交叉编译 | `CMakeLists.txt`、`docs/android.md` | 确认 Android toolchain、ABI、平台版本和可执行产物 |
| 推送运行 | `cmake --install` 产物、`adb push` 目录 | 确认 `bin/`、`lib/`、模型文件和 `LD_LIBRARY_PATH` 的关系 |
| 最小验证 | `examples/simple/simple.cpp`、`include/llama.h` | 用 `llama-simple` 验证模型加载、context 创建和 `llama_decode()` 能跑通 |

链路如下：

```text
宿主机准备 ANDROID_NDK
  -> 用 CMake Toolchain 交叉编译 llama.cpp
  -> 安装到本地目录
  -> adb push 到手机
  -> 在设备侧配置 LD_LIBRARY_PATH
  -> 运行 llama-simple / 其他可执行工具
```

## 1. Android 交叉编译环境

交叉编译的流程是在机器A上编译生成在机器B上运行的可执行文件，随后把可执行文件推送到机器B运行，而这里机器A和机器B的系统架构不同，所以需要在编译过程中指定编译器和相关工具链。对于安卓开发来说，交叉编译工具链是[ANDROID_NDK](https://developer.android.google.cn/ndk/downloads?hl=zh-cn)，其安装包括下载、解压、设置环境变量的步骤。

- 步骤1：下载最新版软件包,  [获取地址](https://developer.android.google.cn/ndk/downloads?hl=zh-cn)(选择对应平台最新稳定版, 点击后出现 “Android 软件开发套件许可协议”，勾选后鼠标右键下载按钮可以复制下载链接)

	```bash
	# 服务器端运行
	# 到指定目录 下载 解压 android_ndk 
	cd ~ && mkdir android_ndk && cd ~/android_ndk
	wget https://googledownloads.cn/android/repository/android-ndk-r29-linux.zip
	unzip android-ndk-r29-linux.zip # 这个文件名和下载的版本有关
	# 删除压缩包
	rm android-ndk-r29-linux.zip # 这个文件名和下载的版本有关
	
	# 进入并记住解压后的目录
	# 在目录用"pwd"命令可以获取绝对路径
	cd android-ndk-r29 # 这个目录和下载的版本有关 可以通过ls -lah 显示目录
	```

- 步骤2：配置环境变量

	```bash
	# 服务器端运行
	# 通常会配置ANDROID_NDK_ROOT的环境变量
	# 但MNN中在project/android/build_64.sh 中使用的是$ANDROID_NDK环境变量 所以都设置一下
	➜ export ANDROID_NDK="$HOME/android_ndk/android-ndk-r29" # 环境变量
	➜ $ANDROID_NDK/ndk-build --version	# 验证环境变量
	GNU Make 4.3
	Built for x86_64-pc-linux-gnu
	Copyright (C) 1988-2020 Free Software Foundation,  Inc.
	License GPLv3+: GNU GPL version 3 or later <http://gnu.org/licenses/gpl.html>
	This is free software: you are free to change and redistribute it.
	There is NO WARRANTY,  to the extent permitted by law.
	
	# 在命令行单次export只会在当前命令行有效 新开的终端不生效
	# 需要把环境变量写到shell的配置文件中 bash对应~/.bashrc zsh对应~/.zshrc
	# !!注意这里重定向是重定向文件末尾 '>>' 符号
	echo 'export ANDROID_NDK="$HOME/android_ndk/android-ndk-r29"' >> ~/.zshrc # 环境变量
	echo 'export ANDROID_NDK_ROOT="$HOME/android_ndk/android-ndk-r29"'  >> ~/.zshrc # 环境变量
	echo 'export PATH="$ANDROID_NDK:$PATH"' >> ~/.zshrc
	# 验证
	➜  ndk-build
	Android NDK: Could not find application project directory !
	Android NDK: Please define the NDK_PROJECT_PATH variable to point to it.
	/root/android_ndk/android-ndk-r29/build/core/build-local.mk:151: *** Android NDK: Aborting    .  Stop.
	```

`llama.cpp` 的 Android 构建核心依赖是：

- NDK 提供的 `android.toolchain.cmake`
- 目标 ABI，例如 `arm64-v8a`
- 目标平台版本，例如 `android-28`

`ANDROID_NDK`安装完成后，下面的环境变量是可用的：

```bash
echo $ANDROID_NDK
test -f "$ANDROID_NDK/build/cmake/android.toolchain.cmake" && echo ok
```

## 2. 交叉编译 llama.cpp

参考[官方文档](https://github.com/ggml-org/llama.cpp/blob/master/docs/android.md)，最小交叉编译命令如下：

```bash
# 克隆仓库
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp

cmake \
  -DCMAKE_TOOLCHAIN_FILE=$ANDROID_NDK/build/cmake/android.toolchain.cmake \
  -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM=android-28 \
  -DCMAKE_C_FLAGS="-march=armv8.7a" \
  -DCMAKE_CXX_FLAGS="-march=armv8.7a" \
  -DGGML_OPENMP=OFF \
  -DGGML_LLAMAFILE=OFF \
  -B build-android

cmake --build build-android --config Release -j256
cmake --install build-android --prefix {install-dir} --config Release
```

上面几个参数里，最需要注意的是：

- `CMAKE_TOOLCHAIN_FILE`
  - 指向 NDK 的 Android CMake toolchain
- `ANDROID_ABI=arm64-v8a`
  - 当前主流 Android 端侧设备一般用这个
- `ANDROID_PLATFORM=android-28`
  - 要和你的目标设备系统版本兼容
- `-march=armv8.7a`
  - 针对目标 CPU 指令集做进一步约束
- `GGML_OPENMP=OFF`
  - Android 端经常会先关掉，减少额外依赖

## 3. 推送到adb设备

编译完成后，把安装目录和模型以及动态执行库一起推送到`adb`设备上：

```bash
adb shell "mkdir /data/local/tmp/llama.cpp"
adb push {install-dir} /data/local/tmp/llama.cpp/
adb push {model}.gguf /data/local/tmp/llama.cpp/
```
`llama.cpp`使用的模型格式以`gguf`格式为主，这里以[Qwen/Qwen3-1.7B-GGUF](https://huggingface.co/Qwen/Qwen3-1.7B-GGUF)为例，下载后放在本地 `{model}.gguf`。

`GGUF` 是 `llama.cpp` 当前主要使用的模型容器格式，文件名里常见的 `Q8`、`Q4`、`F16` 表示权重量化精度。端侧部署时主要看两件事：

- 模型能不能放进设备内存
- 速度和输出质量是否能接受

常见格式如下：

| 格式 | 说明 | 适合场景 |
|------|------|----------|
| `F16` / `BF16` | 半精度权重，体积最大，质量最接近原模型 | 内存充足、优先保证质量 |
| `Q8_0` | 8 bit 量化，质量损失较小，体积约为 F16 的一半 | 端侧质量优先，内存还比较宽裕 |
| `Q6_K` | 6 bit K-quant，体积和质量折中 | 比 `Q8_0` 更省内存，质量仍比较稳 |
| `Q5_K_M` | 5 bit K-quant，中等压缩 | 常见的端侧折中选择 |
| `Q4_K_M` | 4 bit K-quant，体积小，速度和内存压力更友好 | Android 端常用的起步选择 |
| `Q4_0` | 早期 4 bit 格式，兼容性好，质量通常弱于 `Q4_K_M` | 做兼容测试或后端算子测试 |
| `IQ4_NL` | 4 bit 量化变体，质量/体积折中更激进 | 内存紧张时测试对比 |


## 4. 设备侧运行

推送完成后，在设备侧进入目录执行：

```bash
➜ adb shell
➜ cd /data/local/tmp/llama.cpp
➜ LD_LIBRARY_PATH=lib ./bin/llama-simple -m {model}.gguf -c {context-size} -p "{your-prompt}"

```

这条命令是 Android 端最小运行时依赖：

- `LD_LIBRARY_PATH=lib`：让可执行文件先从当前安装目录里的 `lib/` 找依赖
- `./bin/llama-simple`：用官方最小示例先验证运行链路
- `-m`：指定模型文件
- `-c`：指定 context size
- `-p`: 直接给一个 prompt 验证生成


## 5. 其它测试

参考[官方文档](https://github.com/ggml-org/llama.cpp)，`llama.cpp` 还提供了几个测试工具：
- `tools/llama-bench/llama-bench.cpp`：评估模型的预填充/解码速度
- `tools/server`：`OpenAI API` 兼容的`HTTP`推理服务器
- `tools/cli/cli.cpp`：命令行对话工具
