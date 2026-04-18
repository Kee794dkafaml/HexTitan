# HexTitan 项目级记忆

## 最重要

- 所有协作回复默认使用简体中文。
- 当前项目运行环境是 Windows，命令优先使用 PowerShell。
- 不要假设系统 PATH 里已经有 `cmake`、`ninja` 或完整的 MSVC 工具链。
- 这份记忆文件按“事实 + 阻塞”口径维护，不把“代码里写了”硬吹成“本机今天能直接跑”。

## 项目结构

- 当前主线：`Engine/ + Training/`
- `Engine/`：C++20 引擎、GUI、MCTS、自对弈、Arena、ONNX 推理接入。
- `Training/`：Python 训练、数据准备、自动/半自动闭环脚本、模型与数据产物。
- `external/`：当前仓库已 vendored 本地 GUI 依赖源码：`glfw`、`glad`、`imgui`，用于离线 CMake 配置。
- `build-vs/`：推荐的 Visual Studio 构建目录；可删可重建，不应作为事实来源。
- 根目录 `src/` 与根目录 `CMakeLists.txt`：较早阶段原型/遗留实现，不作为当前闭环主入口。

## 当前开发现状（2026-04-16 已核实）

- 当前分支：`feature/v3.1-defense-curriculum`
- 最近代码升级点：`2026-04-12` 提交 `feat: Implement HexTitan v3.1 - Defense curriculum learning`
- `Engine/src/main_selfplay.cpp` 已实现：
  - 历史对手池采样
  - 后手防守课程开局
  - 单机环境变量调参
  - 向 `selfplay_data.jsonl` 追加写出训练样本
- `Engine/src/main_arena.cpp` 已实现：
  - 候选模型 vs 当前最佳模型的 Arena 门控评估
  - 输出 `[ARENA_RESULT]` 供 Python 编排脚本解析
- `Engine/src/core/` 当前本地已确认存在：
  - `Bitboard.hpp`
  - `HexBoard.hpp`
  - `Types.hpp`
- `Engine/src/inference/` 当前本地已确认存在：
  - `NeuralNet.h`
  - `NeuralNet.cpp`
- `Training/auto_trainer.py` 与 `Training/semi_auto_trainer.py` 已实现：
  - 归档新对局数据
  - 维护最近 `20` 轮 replay window
  - 训练前备份当前最佳模型
  - 调用 `prepare_rl_data.py` + `train_rl.py`
  - 调用 Arena 做接受/回滚
  - 接受后更新 `Training\models\opponent_pool`
- `Training/auto_trainer.py` 与 `Training/semi_auto_trainer.py` 当前本地已改为：
  - Arena 评估默认 `100` 局
- `Training/train_rl.py` 已按单机 `4090` 默认值接入 RL 训练环境变量，默认：
  - `HEXTITAN_TRAIN_BATCH=2048`
  - `HEXTITAN_TRAIN_WORKERS=6`
  - `HEXTITAN_TRAIN_PREFETCH=4`
  - `HEXTITAN_TRAIN_AMP=1`
  - `HEXTITAN_TRAIN_TF32=1`

## 已确认的本机环境

- Visual Studio：`Visual Studio Community 2026`
- VS 安装目录：`D:\Dev\App\VS2022\VS2022`
- CMake 路径：`D:\Dev\App\VS2022\VS2022\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe`
- 可用生成器：`Visual Studio 18 2026`
- MSVC 编译器目录：`D:\Dev\App\VS2022\VS2022\VC\Tools\MSVC\14.50.35717`
- VS Code 当前建议固定设置：
  - `cmake.sourceDirectory = D:/Dev/Code/HexTitan/Engine`
  - `cmake.buildDirectory = ${workspaceFolder}/build-vs`
  - `cmake.generator = Visual Studio 18 2026`
  - `cmake.platform = x64`
  - `cmake.configureOnOpen = false`
- `Engine\libs\onnxruntime\` 当前本地已补齐可用 Windows GPU 包；重新配置/编译不再卡在该目录缺失。

## 最近实际运行记录

- 本地原始自动闭环日志最近停在 `2026-02-25`
- 云端同步回本地的证据文件已确认存在于 `Training\archive\`：
  - `cloud_auto_trainer_20260412.log`
  - `cloud_FINAL_PERFORMANCE_REPORT_20260412.md`
  - `data_iter_10021.jsonl`
  - `data_iter_10022.jsonl`
- 云端 `Training\auto_trainer.log` 显示：
  - `Iteration 10021`：Arena `89/100`，`WinRate=0.8900`，通过
  - 已写入 `Training\models\opponent_pool\accepted_iter_10021.onnx`
  - `Iteration 10022` 进行中过出现过 `HexTitan_SelfPlay` 被 `SIGKILL: 9` 杀掉的记录，说明高配参数稳定性一般
- `Training\semi_auto_trainer.log` 最近记录在 `2026-02-20`，`Iteration 10012` 被拒绝并回滚
- 当前本地工作区已存在：
  - `Training\models\opponent_pool\accepted_iter_10021.onnx`
  - 云端同步回来的 `data_iter_10021.jsonl / data_iter_10022.jsonl`
- `2026-04-16` 本地最小冒烟验证已通过：
  - `HexTitan_SelfPlay.exe` 用极小参数成功跑完 `2` 局并写出 `selfplay_data.jsonl`
  - `HexTitan_Arena.exe` 用极小参数成功跑完 `2` 局并输出 `[ARENA_RESULT]`

## 关键依赖

- C++ 标准：`C++20`
- 构建系统：`CMake >= 3.20`
- GUI 依赖：`GLFW`、`Glad`、`ImGui`
- 推理依赖：`ONNX Runtime CUDA`
- Python 训练依赖：`PyTorch`、`NumPy`、`onnx`、`onnxruntime`

## 模型与数据路径约定

- 主 RL ONNX：`Training\models\hextitan_v2_rl.onnx`
- 主 RL 权重：`Training\models\best_model_rl.pth`
- 历史对手池：`Training\models\opponent_pool`
- 自对弈输出：项目根目录 `selfplay_data.jsonl`
- RL 数据缓存：`Training\data\processed\rl_memmap`
- 训练归档目录：`Training\archive`
- 备份目录：`Training\models\backup`

## 当前闭环策略

- 单模型闭环，不做分布式。
- 自对弈侧当前代码已支持：
  - 历史对手池采样
  - 后手防守课程开局
  - 环境变量调参
- 训练通过 Arena 验证后，编排脚本会把 accepted ONNX 快照写入 `Training\models\opponent_pool`

## 已确认阻塞 / 风险

- `Engine\libs\onnxruntime\` 仍然是本地外部依赖目录，并且被 `.gitignore` 排除；当前这台机器已补齐，但换机后仍可能缺。
- Python 编排脚本当前硬编码的是 `build\bin\HexTitan_SelfPlay.exe` 和 `build\bin\HexTitan_Arena.exe`，而本机最近确认存在产物的是 `build-vs\bin\Release\`；两套路径口径不一致。
- `Engine/CMakeLists.txt` 已改为优先使用仓库内 `external\glfw`、`external\glad`、`external\imgui`；不再依赖 `FetchContent` 上 GitHub 拉依赖。
- VS Code 若仍卡在 `Configuring project`，优先怀疑是旧的 CMake/Git 进程没退出，而不是重新回到联网拉依赖逻辑。
- 根目录旧版 `CMakeLists.txt` 仍存在，而且也已同步改成使用本地 `external/`；但它不是当前主线入口，别拿它当日常闭环入口。

## 不要再踩的坑

- 不要再用 `Visual Studio 17 2022` 生成器，这台机器实际装的是 VS 18。
- 之前 `cmake` 不在 PATH，直接用上面的绝对路径最稳。
- 之前报过 `MSB8020 / v143 not found`，已经通过补齐 C++ 工具链解决。
- 别把根目录旧版 `src/` 当当前主线，那是早期原型，不是现在闭环主要战场。
- 别再让 VS Code 默认开项目就自动 `Configure`，这会把旧缓存、旧进程和错误目录口径搅一起。
- 别再用 `build/ + Ninja` 当默认开发口径；当前本机推荐只走 `build-vs + Visual Studio 18 2026`。
- 别以为删了 `build/` 或 `build-vs/` 是删源码；那俩本来就是可重建构建目录。

## 当前选定云机画像

- 优先机器：`1 x RTX 4090 24GB`
- CPU：`AMD EPYC 7K62`，平台给 `8` 核
- 内存：`64GB`
- 磁盘：`系统盘 200GB + 数据盘 50GB`
- 结论：当前 Hex 单机闭环优先选 `4090`，不选 `A100 40GB`
- 原因：现阶段模型小，`4090` 的吞吐/价格比更合适；瓶颈更容易出在 `8` 核 CPU 和 `50GB` 数据盘，而不是显存

## 带前置条件的构建命令

- 前置条件：本地已放置可用的 ONNX Runtime GPU 包到 `Engine\libs\onnxruntime\`
- 当前仓库已内置 `external\glfw`、`external\glad`、`external\imgui`，正常配置不再访问 GitHub

```powershell
& 'D:\Dev\App\VS2022\VS2022\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe' -S Engine -B build-vs -G 'Visual Studio 18 2026' -A x64
& 'D:\Dev\App\VS2022\VS2022\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe' --build build-vs --config Release --target HexTitan_SelfPlay
& 'D:\Dev\App\VS2022\VS2022\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe' --build build-vs --config Release --target HexTitan_Arena
```

## Python 校验命令

```powershell
python -m py_compile Training\prepare_rl_data.py Training\auto_trainer.py Training\semi_auto_trainer.py
```

## 自对弈关键环境变量

- `HEXTITAN_SP_GAMES`
- `HEXTITAN_SP_SIMS`
- `HEXTITAN_SP_THREADS`
- `HEXTITAN_SP_BATCH`
- `HEXTITAN_SP_EXPLORE_MOVES`
- `HEXTITAN_SP_EXPLORE_TEMP`
- `HEXTITAN_SP_EXPLOIT_TEMP`
- `HEXTITAN_SP_POOL_RATIO`
- `HEXTITAN_SP_CURRIC_RATIO`
- `HEXTITAN_SP_DEFENDER_BIAS`
- `HEXTITAN_SP_POOL_KEEP`

## Arena 关键环境变量

- `HEXTITAN_ARENA_SIMS`
- `HEXTITAN_ARENA_THREADS`
- `HEXTITAN_ARENA_BATCH`
- `HEXTITAN_ARENA_TEMP`

## 4090 单机推荐参数

- 自对弈默认值已经按 4090 调整为：`HEXTITAN_SP_THREADS=7`、`HEXTITAN_SP_BATCH=16`
- Arena 默认值已经按 4090 调整为：`HEXTITAN_ARENA_THREADS=7`、`HEXTITAN_ARENA_BATCH=16`
- RL 训练默认值已经按 4090 调整为：
  - `HEXTITAN_TRAIN_BATCH=2048`
  - `HEXTITAN_TRAIN_WORKERS=6`
  - `HEXTITAN_TRAIN_PREFETCH=4`
  - `HEXTITAN_TRAIN_AMP=1`
  - `HEXTITAN_TRAIN_TF32=1`
- 如果遇到显存不足，优先把 `HEXTITAN_TRAIN_BATCH` 降到 `1536` 或 `1024`
- 如果遇到 CPU 打满导致自对弈抖动，优先把 `HEXTITAN_SP_THREADS` 降到 `6`

## 维护建议

- 如果以后换机器，优先更新本文件里的 VS 版本、CMake 路径、生成器和 ONNX Runtime 本地目录位置。
- 如果构建目录失效，先确认 `Engine\libs\onnxruntime\` 是否存在，再重新跑 CMake 配置命令，别迷信旧的 `build/` 或 `build-vs/` 目录。
- 如果后续继续以 `build-vs` 为主，记得同步修正 Python 编排脚本里的 `build\bin\*.exe` 路径口径。
- 如果 `external/` 里的 vendored 依赖以后升级版本，记得同步更新本文件，别让后人以为还在走 `FetchContent`。
