# HexTitan 项目级记忆

## 最重要

- 所有协作回复默认使用简体中文。
- 当前项目运行环境是 Windows，命令优先使用 PowerShell。
- 不要假设系统 PATH 里已经有 `cmake`、`ninja` 或完整的 MSVC 工具链。
- 这份记忆文件只保留“当前事实 + 硬前提 + 明确风险”，不写流水账。

## 项目结构

- 当前主线：`Engine/ + Training/`
- `Engine/`：C++20 引擎、GUI、MCTS、自对弈、Arena、ONNX 推理接入。
- `Training/`：Python 训练、数据准备、自动/半自动闭环脚本、模型与数据产物。
- `external/`：仓库内已 vendored `glfw`、`glad`、`imgui`，正常离线配置不再访问 GitHub。
- `build-vs/`：当前推荐的 Visual Studio 构建目录；可删可重建，不应当作事实来源。
- 根目录 `src/` 与根目录 `CMakeLists.txt`：早期原型/遗留入口，不是当前闭环主战场。

## 当前状态（2026-04-26 已核实）

- 当前工作分支：`codex/light-unattended-auto-trainer`
- 最近主线升级点：`2026-04-12` 提交 `feat: Implement HexTitan v3.1 - Defense curriculum learning`
- `Engine/src/main_selfplay.cpp` 已支持：
  - 历史对手池采样
  - 后手防守课程开局
  - 环境变量调参
  - 向项目根目录 `selfplay_data.jsonl` 追加写训练样本
- `Engine/src/main_arena.cpp` 已支持候选模型 vs 当前最佳模型评测，并输出 `[ARENA_RESULT]` 供 Python 编排解析。
- 当前本地闭环口径：只用 `Training\semi_auto_trainer.py` 做单轮人工确认编排；本阶段不启用 `Training\auto_trainer.py` 长循环。
- 当前基线关系：
  - 主基线：`Training\models\opponent_pool\accepted_iter_10021.onnx`
  - 次锚点：`Training\models\opponent_pool\anchor_v2_rl.onnx`
  - 弱基准：`Training\models\hextitan_v1.onnx`
- 当前 staged Arena 口径：
  - `smoke_10021`：`20` 局，门槛 `13/20`
  - `gate_10021`：`100` 局，接受线 `0.55`
  - `trend_v2`：`20` 局，只记趋势，不参与接受判定
- `2026-04-26` 本地已修复 4 个训练闭环审查问题：
  - `auto_trainer.py` / `semi_auto_trainer.py` 的对手池裁剪会保护 `accepted_iter_10021.onnx`
  - `auto_trainer.py` 缺失 `anchor_v2_rl.onnx` 时可由当前 `hextitan_v2_rl.onnx` 在 backup 阶段自举
  - `train_rl.py` 导出 `hextitan_v2_rl.onnx` 前会回读 `best_model_rl.pth`
  - 非空小样本 replay 已允许 partial batch；真正空 replay 会显式报错
- `2026-04-26` 本地 Python 校验已通过：
  - `python -m py_compile Training\auto_trainer.py Training\semi_auto_trainer.py Training\train_rl.py`
  - `python -m pytest tests -q`，结果 `40 passed`
- 最近明确的本地受控小循环结果仍是 `Iteration 10023 REJECTED`：
  - `smoke_10021=11/20`
  - `gate_10021` 未触发
  - `trend_v2=11/20`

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
- `Engine\libs\onnxruntime\` 当前本地已补齐可用 Windows GPU 包。

## 关键路径约定

- 主 RL ONNX：`Training\models\hextitan_v2_rl.onnx`
- 主 RL 权重：`Training\models\best_model_rl.pth`
- 历史对手池：`Training\models\opponent_pool`
- 固定 gate baseline：`Training\models\opponent_pool\accepted_iter_10021.onnx`
- 次锚点：`Training\models\opponent_pool\anchor_v2_rl.onnx`
- 弱基准：`Training\models\hextitan_v1.onnx`
- 自对弈输出：项目根目录 `selfplay_data.jsonl`
- RL 数据缓存：`Training\data\processed\rl_memmap`
- 训练归档目录：`Training\archive`
- 备份目录：`Training\models\backup`

## 当前闭环策略

- 单模型闭环，不做分布式。
- 当前训练池只保留 `10021 + anchor_v2_rl` 两个锚点；`v1` 不回训练池，避免弱对手污染分布。
- 当前受控自对弈口径：`HEXTITAN_SP_GAMES=150`、`HEXTITAN_SP_POOL_KEEP=2`、`HEXTITAN_SP_POOL_RATIO=0.10`
- 每轮流程：自对弈 -> 归档/合并 -> 训练 -> `smoke_10021` -> 通过后再跑 `gate_10021` -> 无论如何都记 `trend_v2`
- 连续 `2-3` 轮若仍停在 `11/20` 左右，不要继续蛮干，先复盘训练起点和样本分布。
- 当前额外约束：
  - `accepted_iter_10021.onnx` 是固定 gate baseline，不参与自动裁剪
  - `anchor_v2_rl.onnx` 可由当前 best ONNX 自举，但 `accepted_iter_10021.onnx` 仍是硬前置
  - `hextitan_v2_rl.onnx` 必须始终对应 `best_model_rl.pth` 的最佳 checkpoint

## 已确认阻塞 / 风险

- `Engine\libs\onnxruntime\` 被 `.gitignore` 排除；当前机器已补齐，换机仍可能缺。
- Python 编排脚本仍硬编码 `build\bin\HexTitan_SelfPlay.exe` / `build\bin\HexTitan_Arena.exe`，而本机最近确认的产物路径是 `build-vs\bin\Release\`。
- `accepted_iter_10021.onnx` 仍然是 smoke/gate 的硬依赖；脚本虽会保护它，但人工手删、换机漏拷或 `opponent_pool` 不完整，评测链会直接炸。
- `anchor_v2_rl.onnx` 允许自举，但如果它和 `hextitan_v2_rl.onnx` 同时缺失，`auto_trainer.py` 启动仍会失败。
- 本机 `150` 局自对弈就是慢；工具超时不等于进程挂了，先看 `HexTitan_SelfPlay.exe` 和 `selfplay_data.jsonl` 是否仍在增长。
- 根目录旧版 `CMakeLists.txt` 不是当前主线入口，别拿它当日常闭环入口。

## 常用命令

```powershell
& 'D:\Dev\App\VS2022\VS2022\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe' -S Engine -B build-vs -G 'Visual Studio 18 2026' -A x64
& 'D:\Dev\App\VS2022\VS2022\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe' --build build-vs --config Release --target HexTitan_SelfPlay
& 'D:\Dev\App\VS2022\VS2022\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe' --build build-vs --config Release --target HexTitan_Arena
```

```powershell
python -m py_compile Training\auto_trainer.py Training\semi_auto_trainer.py Training\train_rl.py
python -m pytest tests -q
```

## 关键环境变量

- 自对弈：`HEXTITAN_SP_GAMES`、`HEXTITAN_SP_THREADS`、`HEXTITAN_SP_BATCH`、`HEXTITAN_SP_POOL_RATIO`、`HEXTITAN_SP_CURRIC_RATIO`、`HEXTITAN_SP_POOL_KEEP`
- Arena：`HEXTITAN_ARENA_SIMS`、`HEXTITAN_ARENA_THREADS`、`HEXTITAN_ARENA_BATCH`、`HEXTITAN_ARENA_TEMP`
- RL 训练默认值已按单机 `4090` 调整为：
  - `HEXTITAN_TRAIN_BATCH=2048`
  - `HEXTITAN_TRAIN_WORKERS=6`
  - `HEXTITAN_TRAIN_PREFETCH=4`
  - `HEXTITAN_TRAIN_AMP=1`
  - `HEXTITAN_TRAIN_TF32=1`
- 如果显存不足，优先把 `HEXTITAN_TRAIN_BATCH` 降到 `1536` 或 `1024`
- 如果 CPU 打满导致自对弈抖动，优先把 `HEXTITAN_SP_THREADS` 降到 `6`

## 接力提醒

- 下一窗口仍按当前受控小循环口径推进，不要直接恢复 `auto_trainer.py` 长循环。
- 不要把 `v1` 放回训练池。
- 如果换机器，优先更新本文件里的 VS 版本、CMake 路径、生成器和 ONNX Runtime 本地目录位置。
