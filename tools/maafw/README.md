# MaaFramework 源码与重建说明

MaaResonance 于 2026-12-20 修改了 Windows x64 版 MaaFramework 的 OCR 裁切与历史记录回收。主程序和 Python Agent 动态加载此库。修改过的库沿用上游 GNU LGPL 第 3 版，附上 `LGPL-3.0.md` 和 `GPL-3.0.txt`。上游版权声明随源文件保留。

2026-12-21 修正了 `And` 和 `Or` 嵌套识别的历史查询。父结果写入时，从原始记录补回组装期间已回收的子结果。回收时保留仍可查询的父结果引用的所有子结果，包括未命中和同名的项。此改动只保留识别详情，图片缓存和任务历史上限保持不变。

| 项目 | 版本 |
| --- | --- |
| [MaaFramework](https://github.com/MaaXYZ/MaaFramework) | v5.12.1，`e6aa89259ff6907197becebdeb8efc0074f13dfc` |
| [MaaUtils](https://github.com/MaaXYZ/MaaUtils) | `0c2556cfcff85eab8c2fa4529d71e37c310a3b78` |
| [MaaDeps](https://github.com/MaaXYZ/MaaDeps/releases/tag/v2.12.2) | v2.12.2，x64-windows 的 devel、runtime 两个压缩包 |

安装包的 `maafw-source` 目录包含上述两个代码仓库的原始源码 `MaaFramework-source.zip`、本项目改动 `5.12.1-memory.patch`、构建脚本和许可证。可用 `manifest.json` 核对原包 DLL 与源文件的 SHA-256。重新编译的文件会受工具链和时间戳影响。

## 从安装包重建

在装有 Git、Python 3.12、Visual Studio 2022 C++ 生成工具和 Windows SDK 的电脑上，打开 x64 Native Tools 命令行，进入 `maafw-source`。选择尚不存在的短路径作为工作目录。

```cmd
python -m pip install cmake==3.31.6 ninja==1.11.1.4
python build_memory_framework.py --work C:\maa-rebuild --download
```

离线重建时可提前准备 `MaaDeps-x64-windows-devel.tar.xz` 和 `MaaDeps-x64-windows-runtime.tar.xz`，将 `--download` 换成 `--downloads C:\your-cache`。脚本会校验两包摘要并将补丁应用到新工作目录。生成物是 `C:\maa-rebuild\build\bin\MaaFramework.dll`。

如需自行修改库，可编辑工作目录下的 `src`，再执行 `cmake --build C:\maa-rebuild\build --target MaaFramework --parallel 4`。关闭宿主和 Agent 后，在独立副本中替换以下两个动态库，保留原文件用于恢复。

- `maafw\MaaFramework.dll`
- `python\Lib\site-packages\maa\bin\MaaFramework.dll`

## 从项目构建

使用与工作流一致的 v5.12.1 x64 SDK，准备好 `deps/bin`、`deps/include`、`deps/lib`、`deps/share` 和 OCR 模型。在全新的项目构建目录执行以下命令。`--deploy` 会将构建出的 DLL 写入该目录中的 SDK 和 Python 运行时。

```cmd
git clone --depth 1 --branch v5.12.1 https://github.com/MaaXYZ/MaaFramework.git deps/framework
git -C deps/framework submodule update --init --depth 1 source/MaaUtils
python -m pip install -r tools/requirements.txt cmake==3.31.6 ninja==1.11.1.4
python tools/setup_python_runtime.py win x86_64
python tools/build_memory_framework.py --work C:\maa-ci --source deps/framework --download --deploy
set MAA_RESONANCE_MXU_VERSION=v2.3.0
python tools/install.py v0.0.0-local win x86_64 --with-mxu
install\python\python.exe -B tests\verify_windows_runtime.py
install\python\python.exe -B tests\verify_history_retention.py
install\python\python.exe -B tests\verify_ocr_replay.py --package install --direct-only --out C:\maa-ci\lines
install\python\python.exe -B tests\verify_device_screens.py --package install --out C:\maa-ci\screens
```

如再次运行 pip 更新 Python 依赖，请重新编译并部署后再安装。安装阶段检查 SDK、MXU 和 Python 动态库，并校验补丁、源码包、许可证和重建脚本。
