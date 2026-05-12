# HexTitan 比赛版 Windows 部署说明

## 包内容

- `Engine/`：比赛 GUI 程序源码；默认只配置 `HexTitan.exe`。
- `external/`：构建 GUI 所需的 GLFW、GLAD、ImGui 本地源码。
- `Models/hextitan_v2_rl.onnx`：唯一正式模型位置。
- `scripts/Setup-CompetitionWindows.ps1`：下载 ONNX Runtime GPU 1.23.2、检查 CUDA 12/cuDNN 9 依赖、配置 CMake、编译 Release。
- `scripts/Run-CompetitionWindows.ps1`：启动程序；缺少可执行文件时会先调用 setup。
- `scripts/Make-CompetitionZip.ps1`：生成干净比赛包 `dist\HexTitan-competition-windows.zip`。

比赛分支不需要也不携带 `Training/`、训练棋谱、自对弈 replay、memmap、`.pth` checkpoint、Python 训练脚本。把那些玩意儿带到比赛机上，除了把硬盘当沙袋练，没啥正经用。

## 环境要求

1. Windows 10/11 x64。
2. NVIDIA 驱动正常：

   ```powershell
   nvidia-smi
   ```

3. Visual Studio 2022/2026 或 Build Tools，安装：
   - Desktop development with C++
   - MSVC x64 toolset
   - Windows 10/11 SDK
   - C++ CMake tools for Windows

   setup 脚本会用 `vswhere` 读取真实安装版本：只有机器实际装了 VS 2026 才选 `Visual Studio 18 2026`；只有 VS 2022 时选 `Visual Studio 17 2022`。也可以手动指定：

   ```powershell
   pwsh -ExecutionPolicy Bypass -File .\scripts\Setup-CompetitionWindows.ps1 -Generator "Visual Studio 17 2022"
   ```

4. PowerShell 7 推荐，Windows PowerShell 5.1 也可。
5. CUDA/cuDNN：
   - CUDA Toolkit 12.6
   - cuDNN 9.18.1
   - ONNX Runtime GPU 1.23.2，包名固定为 `onnxruntime-win-x64-gpu-1.23.2`
   - 以下 DLL 必须能在 `PATH` 里找到：

     ```powershell
     where.exe cudart64_12.dll
     where.exe cublas64_12.dll
     where.exe cublasLt64_12.dll
     where.exe cufft64_11.dll
     where.exe cudnn64_9.dll
     ```

本分支按本机可运行组合固定到 CUDA 12。`onnxruntime_providers_cuda.dll` 必须依赖 `cublasLt64_12.dll`，不能依赖 `cublasLt64_13.dll`。如果 setup 检测到 ORT CUDA Provider 要 CUDA 13，而系统只有 CUDA 12，会直接停止并说明原因。比赛版默认不隐藏成 CPU fallback；GPU 依赖错了就修环境，别让程序装作没事。

## 下载

Git：

```powershell
git clone -b codex/portable-competition-windows https://github.com/Kee794dkafaml/HexTitan.git
cd HexTitan
```

浏览器 ZIP：

```text
https://github.com/Kee794dkafaml/HexTitan/archive/refs/heads/codex/portable-competition-windows.zip
```

如果使用 release asset，优先下载 `HexTitan-competition-windows.zip`，它比 GitHub 源码 ZIP 更干净。

## 编译

```powershell
pwsh -ExecutionPolicy Bypass -File .\scripts\Setup-CompetitionWindows.ps1
```

setup 脚本会：

- 检查 `Models\hextitan_v2_rl.onnx`。
- 自动查找 `cmake.exe`，优先 PATH，其次 Visual Studio 自带 CMake。
- 通过 `vswhere` 和 `cmake --help` 共同确认生成器；VS 2022 机器选择 `Visual Studio 17 2022`，不会硬塞 `Visual Studio 18 2026`。
- 下载固定包 `onnxruntime-win-x64-gpu-1.23.2.zip` 到 `Engine\libs\onnxruntime`。
- 打印 NVIDIA driver version、CUDA Toolkit version、`nvcc` 路径、cuDNN DLL 路径、ONNX Runtime 包/版本、ORT CUDA Provider 依赖的 `cublasLt` 主版本。
- 校验 ORT CUDA Provider 依赖必须是 `cublasLt64_12.dll`。如果出现 `cublasLt64_13.dll`，说明下载/解压错了包，setup 会停止。
- 编译 `Release` 版 `HexTitan`。
- 把运行需要的 DLL 复制到 `build-vs\bin\Release\`：
  - `onnxruntime.dll`
  - `onnxruntime_providers_cuda.dll`
  - `onnxruntime_providers_shared.dll`
- 把 `Models\hextitan_v2_rl.onnx` 复制到 exe 同目录。

生成路径：

```text
build-vs\bin\Release\HexTitan.exe
```

## 运行

```powershell
pwsh -ExecutionPolicy Bypass -File .\scripts\Run-CompetitionWindows.ps1
```

手动运行也可以：

```powershell
.\build-vs\bin\Release\HexTitan.exe --model .\Models\hextitan_v2_rl.onnx
```

模型查找顺序：

- `--model <path>`
- `HEXTITAN_MODEL_PATH`
- `HexTitan.exe` 同目录
- `HexTitan.exe` 同目录的 `Models\`
- 当前目录的 `Models\`
- 上级目录的 `Models\`

## 生成干净比赛 ZIP

```powershell
pwsh -ExecutionPolicy Bypass -File .\scripts\Make-CompetitionZip.ps1
```

输出：

```text
dist\HexTitan-competition-windows.zip
```

这个 ZIP 不包含：

- `Training/`
- `build-vs/`
- `.git/`
- `Engine/libs/onnxruntime/`
- replay、棋谱、`.pth`、缓存、临时输出

## 常见问题

### 找不到 CMake

安装 VS Build Tools 的 C++ CMake tools，或指定路径：

```powershell
pwsh -ExecutionPolicy Bypass -File .\scripts\Setup-CompetitionWindows.ps1 -CMakePath "C:\Path\To\cmake.exe"
```

### ONNX Runtime 下载失败

手动下载：

```text
https://github.com/microsoft/onnxruntime/releases/download/v1.23.2/onnxruntime-win-x64-gpu-1.23.2.zip
```

解压为：

```text
Engine\libs\onnxruntime
```

解压后建议确认依赖：

```powershell
dumpbin /DEPENDENTS .\Engine\libs\onnxruntime\lib\onnxruntime_providers_cuda.dll
```

正常结果必须包含 `cublasLt64_12.dll`，不应包含 `cublasLt64_13.dll`。如果看到 CUDA 13 DLL，那就不是本分支验证过的运行组合，别硬跑，越硬越离谱。

### CUDA/cuDNN 找不到

先执行：

```powershell
nvidia-smi
where.exe cudart64_12.dll
where.exe cublas64_12.dll
where.exe cublasLt64_12.dll
where.exe cufft64_11.dll
where.exe cudnn64_9.dll
```

缺失 DLL 就安装 CUDA Toolkit 12.6、cuDNN 9.18.1，或把对应 `bin` 目录加到 `PATH`。

### 报 cublasLt64_13.dll

这说明当前 `onnxruntime_providers_cuda.dll` 依赖 CUDA 13，而本分支文档和本机验证组合要求 CUDA 12.6。setup 会报：

```text
ONNX Runtime CUDA Provider requires CUDA 13, but installed CUDA runtime is CUDA 12.
```

解决方式是删除错误 ORT 目录后重新跑 setup：

```powershell
Remove-Item -Recurse -Force .\Engine\libs\onnxruntime -ErrorAction SilentlyContinue
pwsh -ExecutionPolicy Bypass -File .\scripts\Setup-CompetitionWindows.ps1
```
