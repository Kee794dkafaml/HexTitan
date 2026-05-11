# HexTitan 比赛版 Windows 快速运行

## 1. 环境清单

- Windows 10/11 x64。
- NVIDIA RTX 4060 驱动正常，`nvidia-smi` 能运行。
- Visual Studio 2022/2026 或 Build Tools：安装 C++ 桌面开发、MSVC x64、Windows SDK、C++ CMake tools。
- PowerShell 7 推荐：`pwsh`。
- GPU 推理需要 CUDA 12.x + cuDNN 9.x，并且 `cudart64_12.dll`、`cublas64_12.dll`、`cublasLt64_12.dll`、`cudnn64_9.dll` 能在 `PATH` 中找到。
- 不需要 Python，不需要训练数据，不需要 `Training/`。

## 2. Git 下载方式

```powershell
git clone -b codex/portable-competition-windows https://github.com/Kee794dkafaml/HexTitan.git
cd HexTitan
```

## 3. ZIP 下载方式

浏览器打开：

```text
https://github.com/Kee794dkafaml/HexTitan/archive/refs/heads/codex/portable-competition-windows.zip
```

也可以用发布包 `dist\HexTitan-competition-windows.zip`，它是不含 `Training/`、`.git`、`build-vs/` 的干净比赛包。

## 4. 一键编译命令

```powershell
pwsh -ExecutionPolicy Bypass -File .\scripts\Setup-CompetitionWindows.ps1
```

## 5. 一键运行命令

```powershell
pwsh -ExecutionPolicy Bypass -File .\scripts\Run-CompetitionWindows.ps1
```

## 6. 常见错误

- 找不到 CMake：安装 Visual Studio Build Tools 的 C++ 和 CMake 组件，或给 setup 脚本传 `-CMakePath "C:\Path\To\cmake.exe"`。
- ONNX Runtime 下载失败：手动下载 `https://github.com/microsoft/onnxruntime/releases/download/v1.23.2/onnxruntime-win-x64-gpu-1.23.2.zip`，解压为 `Engine\libs\onnxruntime`。
- CUDA/cuDNN 报错：先跑 `nvidia-smi`，再用 `where.exe cudart64_12.dll`、`where.exe cublas64_12.dll`、`where.exe cublasLt64_12.dll`、`where.exe cudnn64_9.dll` 查 PATH。缺哪个补哪个，别硬莽。

详细说明见 [COMPETITION_WINDOWS.md](COMPETITION_WINDOWS.md)。
