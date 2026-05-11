# HexTitan 比赛版 Windows 部署说明

## 这个分支包含什么

- `Engine/`：C++20 GUI 对弈程序源码。
- `external/`：已 vendored 的 GLFW、GLAD、ImGui，离线可用。
- `Models/hextitan_v2_rl.onnx`：最终比赛模型。
- `scripts/Setup-CompetitionWindows.ps1`：下载 ONNX Runtime、配置并编译。
- `scripts/Run-CompetitionWindows.ps1`：构建缺失时自动构建，然后启动程序。

这个分支不包含 `Training/data/`、`Training/models/*.pth`、自对弈棋谱、历史 replay。比赛机器用不上那些东西，带过去就是负重训练，没必要。

## 环境清单

1. Windows 10/11 x64。
2. NVIDIA 显卡驱动，RTX 4060 机器上先确认：

   ```powershell
   nvidia-smi
   ```

3. Visual Studio 2022/2026 或 Build Tools，安装组件：
   - Desktop development with C++
   - MSVC x64 toolset
   - Windows 10/11 SDK
   - C++ CMake tools for Windows

4. PowerShell：
   - 推荐 PowerShell 7：`pwsh`
   - Windows PowerShell 5.1 也能跑脚本

5. ONNX Runtime：
   - 脚本默认下载 `onnxruntime-win-x64-gpu-1.23.2.zip`
   - 下载地址：`https://github.com/microsoft/onnxruntime/releases/download/v1.23.2/onnxruntime-win-x64-gpu-1.23.2.zip`
   - 解压目标：`Engine/libs/onnxruntime`

6. CUDA/cuDNN：
   - GPU 推理建议安装 CUDA 12.x runtime/toolkit 与 cuDNN 9.x。
   - 确保这些 DLL 能在 `PATH` 里找到：`cudart64_12.dll`、`cublas64_12.dll`、`cublasLt64_12.dll`、`cudnn64_9.dll`。
   - 如果 CUDA provider 初始化失败，程序会尝试 CPU fallback；但比赛机器是 4060，别拿 CPU fallback 当正经方案，太慢，纯属给自己找刺激。

## Git 下载方式

```powershell
git clone -b codex/portable-competition-windows https://github.com/Kee794dkafaml/HexTitan.git
cd HexTitan
```

## ZIP 下载方式

浏览器打开：

```text
https://github.com/Kee794dkafaml/HexTitan/archive/refs/heads/codex/portable-competition-windows.zip
```

解压后进入目录。

## 一键准备并编译

```powershell
pwsh -ExecutionPolicy Bypass -File .\scripts\Setup-CompetitionWindows.ps1
```

脚本会做这些事：

- 检查 `Models/hextitan_v2_rl.onnx` 是否存在。
- 查找 `cmake.exe`；优先使用 PATH，其次找 Visual Studio 自带 CMake。
- 自动选择 `Visual Studio 18 2026` 或 `Visual Studio 17 2022` 生成器。
- 下载并解压 ONNX Runtime GPU。
- 执行：

  ```powershell
  cmake -S Engine -B build-vs -G "<Visual Studio Generator>" -A x64
  cmake --build build-vs --config Release --target HexTitan
  ```

生成程序通常在：

```text
build-vs\bin\Release\HexTitan.exe
```

## 运行

```powershell
pwsh -ExecutionPolicy Bypass -File .\scripts\Run-CompetitionWindows.ps1
```

也可以手动运行：

```powershell
.\build-vs\bin\Release\HexTitan.exe --model .\Models\hextitan_v2_rl.onnx
```

程序查找模型的顺序包含：

- `--model <path>`
- 环境变量 `HEXTITAN_MODEL_PATH`
- `HexTitan.exe` 同目录
- 仓库根目录 `Models/hextitan_v2_rl.onnx`
- 兼容旧训练目录 `Training/models/hextitan_v2_rl.onnx`

## 常见问题

### 找不到 CMake

安装 Visual Studio Build Tools，并确认 C++ CMake tools 已勾选。也可以手动传路径：

```powershell
pwsh -ExecutionPolicy Bypass -File .\scripts\Setup-CompetitionWindows.ps1 -CMakePath "C:\Path\To\cmake.exe"
```

### CMake 生成器不匹配

手动指定：

```powershell
pwsh -ExecutionPolicy Bypass -File .\scripts\Setup-CompetitionWindows.ps1 -Generator "Visual Studio 17 2022"
```

### ONNX Runtime 下载失败

手动下载：

```text
https://github.com/microsoft/onnxruntime/releases/download/v1.23.2/onnxruntime-win-x64-gpu-1.23.2.zip
```

把压缩包内的 `onnxruntime-win-x64-gpu-1.23.2` 文件夹解压为：

```text
Engine\libs\onnxruntime
```

再重新运行 setup 脚本。

### GPU provider 报 CUDA/cuDNN 相关错误

先检查：

```powershell
nvidia-smi
where.exe cudart64_12.dll
where.exe cublas64_12.dll
where.exe cublasLt64_12.dll
where.exe cudnn64_9.dll
```

缺哪个补哪个，通常是 CUDA 12.x 或 cuDNN 9.x 没装，或者 `PATH` 没配好。
