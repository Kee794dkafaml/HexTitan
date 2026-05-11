# HexTitan Competition Windows Build

这是给比赛/演示机器准备的最简 Windows 运行分支：只构建 `HexTitan.exe`，自带最终 ONNX 模型，不带训练棋谱、replay 数据和 PyTorch checkpoint。

## 快速运行

```powershell
git clone -b codex/portable-competition-windows https://github.com/Kee794dkafaml/HexTitan.git
cd HexTitan
pwsh -ExecutionPolicy Bypass -File .\scripts\Setup-CompetitionWindows.ps1
pwsh -ExecutionPolicy Bypass -File .\scripts\Run-CompetitionWindows.ps1
```

如果不用 Git，也可以下载分支 ZIP：

```text
https://github.com/Kee794dkafaml/HexTitan/archive/refs/heads/codex/portable-competition-windows.zip
```

## 必要环境

- Windows 10/11 x64。
- NVIDIA RTX 4060 对应驱动，`nvidia-smi` 应能正常运行。
- Visual Studio 2022/2026 或 Build Tools，必须包含 `Desktop development with C++`、MSVC x64 工具链、Windows SDK、C++ CMake tools。
- PowerShell 7 推荐；脚本兼容 Windows PowerShell 5.1。
- GPU 推理建议安装 CUDA 12.x runtime/toolkit 与 cuDNN 9.x，并确保对应 `bin` 目录在 `PATH`。
- 不需要 Python，不需要训练数据。

`scripts\Setup-CompetitionWindows.ps1` 会自动下载 ONNX Runtime GPU `1.23.2` 到 `Engine\libs\onnxruntime`，然后用 CMake 构建 `HexTitan` 目标。

更详细的排错和手动步骤见 [COMPETITION_WINDOWS.md](COMPETITION_WINDOWS.md)。
