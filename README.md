<!-- markdownlint-disable MD033 MD041 -->

<p align="center">
  <img alt="MaaResonance 项目图标" src="./assets/branding/project-icon.png" width="256" height="256" />
</p>

<div align="center">

# MaaResonance

基于 MaaFramework 全新架构的 雷索纳斯 小助手。图像识别 + 模拟控制，解放双手！  
由 [MaaFramework](https://github.com/MaaXYZ/MaaFramework) 强力驱动！  
<a href="https://github.com/DaiMao204/MaaResonance" target="_blank" style="font-weight: bold;">🔗 本项目 GitHub 仓库</a><br>
🌟喜欢本项目就在仓库右上角点个星星吧🌟

</div>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white">
  <img alt="platform" src="https://img.shields.io/badge/platform-Windows%20%7C%20Android%20Emulator-blueviolet">
  <img alt="license" src="https://img.shields.io/github/license/DaiMao204/MaaResonance">
  <br>
  <img alt="commit" src="https://img.shields.io/github/commit-activity/m/DaiMao204/MaaResonance">
  <img alt="stars" src="https://img.shields.io/github/stars/DaiMao204/MaaResonance?style=social">
  <img alt="downloads" src="https://img.shields.io/github/downloads/DaiMao204/MaaResonance/total?style=social">
</p>

<div align="center">

[简体中文](./README.md)

[已有 Mirror酱 CDK？前往 Mirror酱高速下载](https://mirrorchyan.com/zh/projects?rid=MaaResonance)

</div>

## ⚠️免责声明与风险提示

> [!Note]
>
> 本软件为第三方工具，通过识别游戏画面模拟常规交互动作，简化《雷索纳斯》的游戏玩法。本项目遵循相关法律法规。本项目旨在简化用户的重复性操作，不会破坏游戏平衡或提供不公平优势，也绝不会修改任何游戏文件或数据。
>
> 本项目开源、免费，且仅供学习和交流使用。项目源码使用 GNU Affero General Public License v3.0 only 开源；再分发、修改或发布衍生版本时，请遵守 AGPL-3.0-only 及第三方组件各自许可证。开发者团队拥有本项目的最终解释权。因使用本软件而产生的任何问题，均与本项目及开发者无关。
>
> 本项目使用了一定程度的AI编程，可能会导致代码可读性差、开发维护困难等，如遇到问题可提交Issues。

> [!Caution]
>
> 根据《雷索纳斯》公平运营宣言：
>
> 严禁制作、使用、传播第三方软件、插件、外挂和恶意利用游戏BUG等破坏游戏公平性的行为：对破坏游戏公平性的行为，我们将依据后台监控和玩家举报。经核实后被认定为具有上述违规行为的用户，依据情节轻重对其采取惩戒措施，包括但不限于扣除违规收益、冻结游戏账号、永久封禁游戏账号等。
>
> **您应充分了解并自愿承担使用本工具可能带来的所有风险。**

## 使用须知

- 运行 `MaaResonance.exe` 后选择控制器。游戏画面使用 16:9，推荐 `1920x1080` 或 `1280x720`。
- **安卓模拟器**使用 ADB 连接，推荐 MuMu。可使用启动游戏、手动双城跑商和自动双城跑商。
- 自动选线和手动双城的利润估算、采购顺序使用国服行情。接口不可用时使用上次成功获取的报价，任务日志会标明行情来源和时间。首次运行需联网取得行情。
- **国服 PC 客户端（试用）**支持前台和两种后台控制。选择 PC 控制器和官服资源，载入「PC 启动游戏」预设，勾选「打开 PC 游戏（连接前）」和「启动游戏」，再点实例顶部的「开始运行」。游戏已打开时会复用现有窗口。游戏未打开时会从个人和公共桌面、开始菜单查找 `雷索纳斯.lnk`。找不到时，在「打开 PC 游戏（连接前）」中填写快捷方式的完整路径，例如 `C:\Users\Public\Desktop\雷索纳斯.lnk`。
- **游戏已打开并停在更新或标题页时**，同样运行完整的「PC 启动游戏」预设。连接后，「启动游戏」会确认游戏内的资源包下载并等待安装、校验和加载。看到「点击任意位置进入游戏」时会点击进入，遇到可识别的启动公告或登录奖励时会关闭弹窗。若提示必须安装新版客户端，或需要账号登录、验证码、实名认证，任务会停止。请按游戏提示手动处理后再次运行。
- 进入主界面后，三种 PC 控制模式均可运行手动、自动双城跑商。选择「PC 客户端（前台）」时需保持窗口可见，运行期间鼠标由助手控制。
- 如需后台挂机（不占主画面），可按习惯选用 **「PC 客户端（后台-移窗不抢鼠标）」**（不移动物理鼠标，点击/滑动时在后台平移游戏窗口对齐光标）或 **「PC 客户端（后台-移光标）」**（游戏窗口保持原位不动，点击/滑动瞬间短暂借用并复位鼠标）。后台模式下游戏窗口可被其他窗口遮挡，但**不可最小化**；若遇到兼容性问题可随时切回默认的「PC 客户端（前台）」。
- 模拟器和 PC 共用「手动跑商」和「自动跑商」预设，两个预设默认跑到疲劳耗尽。单独添加的跑商任务默认跑 1 轮。升级时沿用已保存的「跑商执行方式」，旧配置未保存该项时只跑 1 轮。手动跑商使用指定的两座城市，自动跑商根据行情选线。
- 两个跑商预设默认使用「智能读取」核对当前账号资料。PC 端的完整资料扫描仍待实机验证。PC 跑商遇到需要重启游戏才能恢复的情况时会停止，并提示手动处理。
- 自动跑商可以指定两座优先城市并同时排除多座城市。进货书上限按每轮往返合计，填 0 即禁用进货书。
- Agent 启动时及运行期间每 5 分钟清理一次 `debug/on_error` 中的框架错误截图，保留最近 3 天内最多 300 张，合计最多 500 MiB。需要长期保留的截图请提前导出。
- 推进主线时，先在游戏中追踪主线任务，回到车站大厅或城内，再选择「主线自动推进（实验性）」预设。模拟器和三种 PC 控制模式共用此预设，PC 需先打开游戏并登录，保持 16:9 窗口且不要最小化。默认关闭体力药和桦石恢复。

## 功能列表

- 启动游戏（安卓模拟器、国服 PC 客户端）
- 手动双城跑商（支持可选的行车自动拾取）
- 自动双城跑商（支持可选的行车自动拾取）
- 「一键自动日常」可勾选任务并调整顺序，包括收菜、商店采购、众志攻坚、活动刷关、每日取景和领奖。只想收菜、签到和领奖时，可选「日常收菜与领奖」。
- 「整顿中心经营」和「蜃息岛经营」均为实验性任务，在一键日常中默认关闭。整顿中心默认只读扫描，蜃息岛默认执行日常收取和好友互动，投资与扩建需单独开启。
- 「跳过剧情」「自动编队」「自动作战（实验性）」都可以单独运行。遇到关卡禁用自动战斗时，助手可改用快斩模式出牌。
- 主线自动推进（实验性）支持模拟器和国服 PC 客户端，可在城内、大厅与大地图追踪任务，自动跳过剧情、编队并推进战斗。禁用原生自动战斗的关卡使用快斩随机甩牌，战败后自动停止。

## 开发相关

- [开发与验收约定](./AGENTS.md)（修改代码、资源或测试前阅读）
- [双端识别与任务回归](./docs/zh_cn/develop/device_regression.md)
- [开发文档](./docs/zh_cn/develop/how_to_develop.md)

更多文档请前往 [MaaFramework](https://github.com/MaaXYZ/MaaFramework) 主仓库查看。

## 开源许可证

本项目使用 GNU Affero General Public License v3.0 only 开源，详见 [LICENSE](./LICENSE)。
发布包中包含的第三方组件按其原许可证授权：

- [MaaFramework](https://github.com/MaaXYZ/MaaFramework)：LGPL-3.0
- [MXU](https://github.com/MistEO/MXU)：AGPL-3.0

## Star 历史

<a href="https://www.star-history.com/#DaiMao204/MaaResonance&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=DaiMao204/MaaResonance&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=DaiMao204/MaaResonance&type=Date" />
   <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=DaiMao204/MaaResonance&type=Date" />
 </picture>
</a>

## 鸣谢

### 核心框架

- [MaaFramework](https://github.com/MaaXYZ/MaaFramework)  
  基于图像识别的自动化黑盒测试框架 | An automation black-box testing framework based on image recognition

### UI 支持

- [MXU](https://github.com/MistEO/MXU)  
  基于 MaaFramework PI V2 协议的通用 GUI 客户端，使用 Tauri + React + TypeScript 构建。

### 开发者

感谢以下开发者对本项目作出的贡献:

[![Contributors](https://contrib.rocks/image?repo=DaiMao204/MaaResonance&max=1000)](https://github.com/DaiMao204/MaaResonance/graphs/contributors)

## 加入我们

- MaaResonance 问题反馈：[Issues](https://github.com/DaiMao204/MaaResonance/issues)
- MaaFramework 开发交流 QQ 群：595990173
- 首版测试反馈：请附带 MXU 日志、截图、任务配置与出错界面截图。
