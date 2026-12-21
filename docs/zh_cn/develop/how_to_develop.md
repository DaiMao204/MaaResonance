# 如何开发

在开始开发前请先阅读 MaaFramework 开发文档的[快速开始](https://maafw.com/docs/1.1-QuickStarted)章节，以便你对MaaFramework 有一个基本的了解。

~~同时，我们还提供了一个[🎞️ 视频教程](https://www.bilibili.com/video/BV1yr421E7MW)以供参考。~~ 视频中使用的版本较老，一切问题须以最新版文档为准。

## 开发前提

使用本教程进行开发则默认你遵守 MaaFramework 衍生项目的相关开发规范以及共识，所有的讨论也将基于以下前提。

0. 拥有一个 GitHub 账号并且已经登录  
1. 使用基于 git 作为版本控制工具  
  如果你还不会用，可以先在[菜鸟教程](https://www.runoob.com/git/git-tutorial.html)进行学习。  
2. 使用 GitHub 托管代码并使用相关 [CI/CD 工作流](https://docs.github.com/zh/actions)  
  项目中附带了一些基于 [GitHub Actions](https://docs.github.com/zh/actions) 的 CI/CD 工作流配置，你可以通过他们来自动进行测试以及将项目打包和发布。  
3. 了解本框架中一些常见的术语  
  MaaFramework 手册中的[术语解释](https://maafw.com/docs/1.2-ExplanationOfTerms)章节介绍了一些基本的专有术语。  

## 开发步骤

0. 本项目基于 MaaFramework 项目模板演进，当前测试包以前端 MXU 和安卓模拟器控制器为主。  
    _（如果你找不到这个按钮，说明你没有登录 GitHub 账号）_

1. 克隆你的项目（地址请修改为您基于本模板创建的新项目地址）。

    ```bash
    git clone https://github.com/<你的用户名>/<你的项目名称>.git
    ```

2. 下载 OCR（文字识别）资源文件 [ppocr_v5.zip](https://download.maafw.xyz/MaaCommonAssets/OCR/ppocr_v5/ppocr_v5-zh_cn.zip) 解压到 `assets/resource/base/model/ocr/` 目录下，确保路径如下：

    ```tree
    assets/resource/base/model/ocr/
    ├── det.onnx
    ├── keys.txt
    └── rec.onnx
    ```

    > [!WARNING]
    > 请注意，您不需要将 OCR 资源文件上传到您的代码仓库中。`.gitignore` 已经忽略了 `assets/resource/model/ocr/` 目录，且 GitHub workflow 在发布版本时会自动配置这些资源文件。

    _如果希望使用其他版本的模型，可以参考[这个说明](https://github.com/MaaXYZ/MaaCommonAssets/tree/main/OCR)。_

3. 进行开发工作。请参考 [MaaFramework 相关文档](https://maafw.com/docs/1.1-QuickStarted)，并按您的业务需求修改 `assets` 目录下的 `resource` 资源文件以及 `interface.json` 文件，然后使用 [开发工具](https://maafw.com/docs/1.1-QuickStarted#%E8%B0%83%E8%AF%95)进行调试。

    构建 Windows x64 的 MXU 包时，按[框架构建说明](../../../tools/maafw/README.md)准备 SDK 和 Python，先运行 `tools/build_memory_framework.py` 编译并部署内存修复，再运行 `tools/install.py`。安装脚本检查宿主与 Python 的动态库，编译 `tools/reco_cache.cpp` 并将插件放入 `install/maafw/plugins`。该插件在主进程中将识别图片缓存限制为最近 64 张。需要调试时，请在启动 MXU 前设置环境变量 `MAA_RESONANCE_DEBUG=1`。插件在首次任务开始时启用框架调试，默认不主动开启。

    打包后，在仓库根目录用包内 Python 验证缓存淘汰及上层进程退出时的 Agent 回收。测试使用内存控制器，无需连接游戏。

    ```powershell
    .\install\python\python.exe -B tests\verify_windows_runtime.py
    .\install\python\python.exe -B tests\verify_history_retention.py
    ```

4. 完成开发后，上传您的代码并发布版本。

    ```bash
    # 配置 git 信息（仅第一次需要，后续不用再配置）
    git config user.name "您的 GitHub 昵称"
    git config user.email "您的 GitHub 邮箱"
    
    # 提交修改
    git add .
    git commit -m "XX 新功能"
    git push origin HEAD -u
    ```

## 发布正式版

日常改动从短分支提交 PR。通过检查与审查后合入 `main`，按 [AGENTS.md](../../../AGENTS.md) 和[双端回归规范](device_regression.md)收尾。以下两个工作流都在 GitHub 仓库的 Actions 页面从 `main` 手动运行。

### 1. 生成候选 ZIP

- 在候选提交中将 `assets/interface.json` 的 `version` 写成最终版本号，例如 `v2.2.0`。准备 `docs/zh_cn/changelog/v2.2.0.md`，首行写 `## v2.2.0 正式版`。从上一个正式版整理变化，先给用户看。不要先创建正式标签。
- 确认需要发布的改动都在 `main`，冻结候选输入并完成历史回放。打开 [install](../../../.github/workflows/install.yml)，点 Run workflow，选择 `main`，勾选 `candidate`。工作流先做资源和回归检查，再构建含 MXU 的 Windows 包。
- 等整个运行成功，从摘要下载 `MaaResonance-win-x86_64-v2.2.0.zip`。Actions 的工件 ZIP 本身就是交付文件，里面直接包含 `MaaResonance.exe`。下载后在 PowerShell 执行以下命令，核对摘要中的 64 位 SHA-256。

```powershell
Get-FileHash -Algorithm SHA256 -LiteralPath .\MaaResonance-win-x86_64-v2.2.0.zip
```

记录提交、运行编号、工件 ID、版本、文件名及哈希。保留原始 ZIP，按双端规范分别解压、回放和实测，保存同一哈希的验收记录。普通分支或 PR 构建仅供 CI，不能转正。

### 2. 预检和发布

在 [release](../../../.github/workflows/release.yml) 中选择 `main`，填写以下参数。

| 输入 | 值 |
| --- | --- |
| `version` | 候选的完整正式版号，包含开头的 `v` |
| `run_id` | 候选 install 运行链接中 `/actions/runs/` 后的数字，不填任务编号或工件 ID |
| `sha256` | 实际验收 ZIP 的完整 SHA-256 |
| `accepted` | 默认不勾选，仅核验。确认同包验收通过并已获得发布授权时才勾选 |

预检会核对来源、候选提交与 `main` 的关系、版本和日志、工件身份、包内版本、ZIP 完整性及哈希。若 `main` 在验收期间有其他提交，仍使用候选提交中的日志和包。若要把新改动一起发布，重新走候选流程。

确认发布时，标签绑定候选提交。工作流上传已核对的原 ZIP，检查草稿附件哈希后才公开。Mirror 酱下载该版本的确切附件，复核同一 SHA-256 后分发。确认 GitHub 版本、公开附件、日志和 Mirror 酱稳定通道一致。

### 中断处理

- 取不到原工件或哈希不符时停止。需要重建时另行生成候选并重新验收。
- 创建标签或草稿后中断，先核对候选提交、标签、草稿 ID 和附件摘要，再处理未完成的步骤。禁止强推、移动标签或把其他 ZIP 覆盖上去。
- GitHub 已发布但镜像失败时，只重跑当前发布运行中失败的镜像任务。只改日志时编辑 GitHub Release 正文并通过 PR 同步日志文件，无需更换附件。
- 不得通过重跑旧标签工作流发布正式版。历史运行仍使用当时的工作流定义。

### 测试版

测试版继续由推送 `v2.2.0-beta.1` 等预发布标签触发。标签、界面版本和日志须一致。支持 `alpha.N`、`beta.N`、`rc.N`、`dev.N` 和 `ci.N`。Mirror 酱将 beta、rc 放入 beta 通道，其他预发布放入 alpha 通道。普通 `main` 推送和正式标签推送都不会自动发布正式版。

## 常见问题

请参考 [FAQ](./faq.md)

## 更多操作

请参考 [个性化配置](./custom_configure.md)（可选）
