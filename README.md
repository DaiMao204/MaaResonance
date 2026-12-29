<!-- markdownlint-disable MD033 MD041 -->

<div align="center">

<a href="https://github.com/DaiMao204/MaaResonance/releases/latest"><img alt="MaaResonance 项目图标" src="./assets/branding/project-icon.png" width="192" height="192" /></a>

# MaaResonance

基于 [MaaFramework](https://github.com/MaaXYZ/MaaFramework) 的《雷索纳斯》小助手，支持双城跑商、日常、采购、悬赏和经营。

[![最新正式版](https://img.shields.io/github/v/release/DaiMao204/MaaResonance?label=稳定版&color=267451)](https://github.com/DaiMao204/MaaResonance/releases/latest)
![运行环境](https://img.shields.io/badge/Windows-x64-2967a1)
[![下载次数](https://img.shields.io/github/downloads/DaiMao204/MaaResonance/total?label=下载)](https://github.com/DaiMao204/MaaResonance/releases)
[![许可证](https://img.shields.io/github/license/DaiMao204/MaaResonance)](./LICENSE)
[![GitHub Stars](https://img.shields.io/github/stars/DaiMao204/MaaResonance?style=social)](https://github.com/DaiMao204/MaaResonance)

**[下载最新正式版](https://github.com/DaiMao204/MaaResonance/releases/latest)** · [Mirror 酱高速下载](https://mirrorchyan.com/zh/projects?rid=MaaResonance) · [最新正式版更新日志](https://github.com/DaiMao204/MaaResonance/releases/latest) · [问题反馈](https://github.com/DaiMao204/MaaResonance/issues)

</div>

> [!IMPORTANT]
> **从 v1.5.5 升级的玩家请先核对预设。**「一键自动日常」默认采购并刷活动到澄明度不足。只想收菜、签到和领奖，请选「日常收菜与领奖」。载入跑商预设默认跑到疲劳耗尽。只想跑一次往返，请把「跑商执行方式」设为只跑 1 轮。

## ⚠️ 免责声明与风险提示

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

## 快速开始

1. 在 [GitHub 正式版页面](https://github.com/DaiMao204/MaaResonance/releases/latest) 下载 `MaaResonance-win-x86_64-*.zip`，或通过 [Mirror 酱](https://mirrorchyan.com/zh/projects?rid=MaaResonance) 下载。模拟器和国服 PC 客户端共用这一个 Windows x64 包。
2. 完整解压后运行 `MaaResonance.exe`。游戏画面使用 16:9，推荐 `1920×1080` 或 `1280×720`。
3. 选择控制器和官服资源，按下表连接游戏。载入预设后先核对勾选的任务、次数和资源用量，再点实例顶部的「开始运行」。

| 控制器 | 如何使用 |
| --- | --- |
| 安卓模拟器 | 启动模拟器，使用 ADB 连接，推荐 MuMu。可以从模拟器桌面运行「启动游戏」。 |
| PC 客户端（前台） | 保持游戏窗口可见，运行时由助手控制鼠标。 |
| PC 客户端（后台-移窗不抢鼠标） | 点击或滑动时移动游戏窗口对齐光标，不移动物理鼠标。 |
| PC 客户端（后台-移光标） | 游戏窗口保持原位，操作时短暂借用鼠标，完成后复位。 |

**国服 PC 客户端仍在试用。** 后台模式允许其他窗口遮挡游戏，但不能最小化。遇到兼容性问题可切回前台模式。

<details>
<summary>PC 首次启动、游戏更新与登录</summary>

- 载入「PC 启动游戏」预设，保留「打开 PC 游戏（连接前）」和「启动游戏」两项。游戏已启动时会复用现有窗口。
- 助手会在个人桌面、公共桌面和开始菜单查找 `雷索纳斯.lnk`。如果找不到，在「打开 PC 游戏（连接前）」里填写完整路径，例如 `C:\Users\Public\Desktop\雷索纳斯.lnk`。
- 已停在更新页或标题页时，也运行完整预设。助手会确认游戏内资源包下载，等待安装、校验和加载，进入游戏并处理可识别的公告与登录奖励。
- 如果需要安装新版客户端、登录账号、输入验证码或实名认证，任务会停止。手动处理后再运行。

</details>

## 11 个基础预设

| 预设 | 用途和默认行为 |
| --- | --- |
| 一键自动日常 | 可调整任务顺序。默认开启商店采购和限时活动刷关，会使用铁盟币、蓝带紫章、里程点数和澄明度。铁安局、自动跑商、整顿中心和蜃息岛默认关闭。 |
| 日常收菜与领奖 | 收邮件、领取委托奖励和重派、签到、好友助力、营收榜点赞及领奖。 |
| 铁安局每日悬赏 | 可选城市、强敌或星级及等级上限。战后默认尝试逮捕一次，想保留逮捕令请关闭战后逮捕。 |
| 铁安局远程驱逐 | 从列车大厅进入作战终端，逐城挑战驱逐进度未满的关卡，跳过未解锁的城市。 |
| 铁安局本地刷声望 | 先打开目标城市的铁安局。默认刷到城市声望 1 级，方便后续远程驱逐。 |
| 自动跑商 | 根据行情选线，可指定两座优先城市、排除多座城市。每轮往返最多使用 6 本进货书。 |
| 手动跑商 | 指定两座城市往返，去程和回程默认各使用 2 本进货书。 |
| PC 启动游戏 | 打开或连接现有游戏窗口，处理更新并进入大厅。 |
| 主线自动推进（实验性） | 先在游戏内追踪主线并回到大厅或城内。默认跳过剧情、分支选第一项，沿用当前阵容，战败后停止。默认关闭体力药和桦石恢复。 |
| 整顿中心经营（实验性） | 默认只扫描和规划。开启自动执行后，「全项安全托管」和「仅做」会尝试免费删除低效黑月订单。想保留订单，请选「自定义勾选子模块」并取消勾选「黑月低效订单免费删除」。 |
| 蜃息岛经营（实验性） | 默认收取营收和奖励、清理垃圾、帮好友清扫和点赞。投资和扩建需单独开启。 |

**单独运行任务**时，还可以选择商店采购、众志攻坚、限时活动刷关、每日取景、跳过剧情、自动编队或自动作战（实验性）。禁用游戏内自动战斗的关卡可使用快斩模式出牌。

### 跑商前核对

- **异地开局**　从路线两端以外的城市起跑时，默认跳过当地采购和清仓，前往可用的路线端点。旧配置同样默认关闭「异地开局采购」。开启后会全选当地商品，花费铁盟币，中转采购不逐项核算收益。自动跑商的排除城市始终不参与中转采购。
- **交易异常**　遇到用途不明的确认框会停在当前页面，请核实订单后再继续。行情变动后，只有确认交易所拒单、原钱包余额未变且新报价可核实时才尝试补单。中转采购不自动补单。
- **轮数**　模拟器和 PC 共用两个跑商预设。升级时沿用已保存的「跑商执行方式」。旧配置没有该项，或单独添加跑商任务时，默认只跑 1 轮。
- **资源**　不用进货书时，把自动跑商的全程上限或手动跑商的去、回程数量都设为 0。两个预设默认开启撞击钻头、加速弹丸、喝酒和吃便当，默认关闭疲劳药和桦石。多实例同名任务可能只扣除本次补给额度，再次运行前请核对剩余额度。
- **行情**　首次运行需联网获取国服行情。接口暂时不可用时，使用上次成功获取的报价，日志会显示来源和时间。两种跑商模式均可开启行车自动拾取。
- **用书后中断**　同一安装目录按账号和买入城市保留进货记录。已核实扣书、尚未付款时，重跑会跳过用书，重新逐项选货和核价。换路线或切换手动、自动模式也会保留保护。买入回执、总价和货仓核对通过后自动解除。

若提示上次扣书或付款结果待核实，请停止同一账号的所有跑商任务，在游戏里核对进货书库存、持货、钱包和订单。确认没有未处理的交易后，按提示把 `config/trade_restock/` 下对应的那一个 JSON 文件移出目录并备份。重新运行时会按当前配置用书。旧版没有生成的记录和其他安装目录里的记录无法自动识别。
- **账号**　两个预设默认使用「智能读取」核对资料。PC 端完整资料扫描仍待实机验证。

### 断线和异常处理

全局断线自动重连默认关闭。开启后，短时间内多次重连未恢复时，模拟器会尝试重启游戏，PC 端会提示并停止任务。**交易途中断线或成交结果不明时，请先核对所在城市、持货和上一笔订单，再启动跑商。**

同一安装目录中，同一账号只能同时运行一份商店采购。采购记录损坏时会停止，请保留原文件并先核对购买记录。

跑商和账号读取的任务日志在 `config/tasks/对应任务/`，保留本次和最近三次记录。反馈问题时仍请检查截图、原始框架日志和任务配置中的个人信息。

Agent 启动时及运行期间每 5 分钟清理一次 `debug/on_error` 中的错误截图。仅保留最近 3 天内最多 300 张，合计不超过 500 MiB，需要长期留存的截图请提前备份。

## 开发相关

- [开发与验收约定](https://github.com/DaiMao204/MaaResonance/blob/main/AGENTS.md)
- [双端识别与任务回归](https://github.com/DaiMao204/MaaResonance/blob/main/docs/zh_cn/develop/device_regression.md)
- [开发文档](https://github.com/DaiMao204/MaaResonance/blob/main/docs/zh_cn/develop/how_to_develop.md)
- [MaaFramework](https://github.com/MaaXYZ/MaaFramework)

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

感谢以下开发者对本项目作出的贡献。

[![Contributors](https://contrib.rocks/image?repo=DaiMao204/MaaResonance&max=1000)](https://github.com/DaiMao204/MaaResonance/graphs/contributors)

## 加入我们

- MaaResonance 问题反馈：[Issues](https://github.com/DaiMao204/MaaResonance/issues)
- MaaFramework 开发交流 QQ 群：595990173
- 反馈问题时，请写明版本、控制器、任务名、出错时间与复现步骤，附上已遮挡账号等个人信息的 MXU 日志、任务配置和截图。
