# 岚心城商品库存的原生 OCR 回放

`shelf_11.npz` 取自用户提供的 2027-01-01 05:45:35 导出日志包的历史错误截图
`on_error/2026.12.30-11.30.35.603_ManualTwoCityBusinessInitialTransferNeeded.png`。
原 PNG 的 SHA-256 为 `77f5b49b9c769fec36db1cea36a3c407e2be2a8f59b186f6bffeb878522c946c`。
导出时版本为 v2.1.3，历史截图对应的客户端、控制模式和程序版本无法从这张图确认。

原图为 1280×720。仅保留商品列表中连续四行的标题、货架和邻近信息，按原坐标无缩放截取。各数组均为 BGR `uint8`，形状为 `(120, 430, 3)`，不含账号、余额或桌面。下表像素范围不含右端点，库存经原图人工核对。

| 键 | 商品 | X | Y | 标题中心 Y | 当时规划量 | 可见库存 |
| --- | --- | --- | --- | ---: | ---: | ---: |
| lot11 | 岚心锦服 | 500–930 | 134–254 | 167.5 | 9 | 11 |
| lot23 | 黑毛牛排 | 500–930 | 254–374 | 286.5 | 19 | 23 |
| lot62 | 金箔酒 | 500–930 | 374–494 | 406.5 | 52 | 62 |
| lot85 | 刀具 | 500–930 | 494–614 | 526.5 | 73 | 85 |

`config/tasks/AutoTwoCityBusiness/run_log.1.jsonl` 第 176 行记录了同轮稍后的扫描。首行的直接 OCR 曾返回 `1`、`福`、`*11` 和空值，结果为 `no_plausible_candidate`。第 184、195 行重扫时还出现过 `211`。原日志没有这些框的置信度。用 v2.1.3 原包回放本样本时，框 `[578,222,56,25]` 读作 `1`（0.422345），框 `[578,228,56,25]` 读作 `*11`（0.679122）。原包仅首行未读出。

在仓库根目录运行，`$pkg` 为解压目录。默认测试包内业务代码，加 `--source` 可用当前工作树代码和相同的原生框架、模型作对照。

```powershell
& "$pkg/python/python.exe" -B -X utf8 tests/verify_shelf_digits.py --package $pkg --out tmp/shelf-package
& "$pkg/python/python.exe" -B -X utf8 tests/verify_shelf_digits.py --package $pkg --source --out tmp/shelf-source
```

内存控制器提供同一静帧，裁片以外的区域填黑。回放分两步，禁止所有游戏输入。

1. 用包内 `ManualTwoCityBusinessProductScanPage001` 原生识别节点获取页面 OCR 结果，交给 `ManualTwoCityBusinessProductScanPageAction`。商品标题、位置、图标和行内数字均通过真实识别取得。测试仅设置本次扫描的城市、四个目标、规划量和未保留的税率，隔离账号写入和业务日志。核对写入本轮状态的四个库存及扫描结束原因。v2.1.3 原包缺少岚心锦服，应在此检查失败。
2. 用上表位置单独检查每行读取，手动传入已有数字线索标志。反例把首行请求的商品名替换为第二行标题，应拒绝返回首行库存。

`records.json` 保留页面 OCR 框、行内读数、回放代码、原生框架及模型的 SHA-256。若存在货架字形模板 `shelf_digits.npz`，也记录其 SHA-256。页面回放止于扫描，不验证滚动、用书或交易。

## 1 月 1 日 MuMu 复现

`shelf_mumu.npz` 取自同日 06:37:18 导出的 v2.1.3 日志包。原图位于 `on_error/`，采用相同的 BGR 格式、横向范围、行高和键名规则。纵坐标为每张裁片起点。

| 回放名 | 文件名 | 起点 Y | 从上到下的数量 |
| --- | --- | --- | --- |
| mumu-first | `2027.01.01-05.53.50.69_ManualTwoCityBusinessInitialTransferNeeded.png` | 134、254、374、494 | 岚心锦服 11、黑毛牛排 23、金箔酒 62、刀具 85 |
| mumu-last | `2027.01.01-05.55.06.194_ManualTwoCityBusinessProductScanComplete.png` | 200、320、440、560 | 折扇 116、画材 137、纳豆 192、杯面 259 |

两张 PNG 的 SHA-256 依次为 `7af3190a697fb4f1f82d53842ecefe699ac91573302abe314d6049d4b547441a` 和 `cf0e253413272ba2990ebefd49be332d0e207bf32415f43ab4d6d552dc2757a5`。首张图的岚心锦服数量区与 12 月 30 日的样本逐像素相同，不能视作独立的字形。随身听未在单张截图内完整露出，未拼图或计入回放。

自动双城 `run_log.jsonl` 第 24、32、43、62、70、81、100、108、119 行都未取得岚心锦服单批数量。截图来自相邻的错误节点，无法代表每次扫描的同步帧。第二张图用原包原生检测器可读到覆盖 192 中间一位的 `9`，须按框的位置和宽度核查，单个字符不能证明完整数量。

```powershell
& "$pkg/python/python.exe" -B -X utf8 tests/verify_shelf_digits.py --package $pkg --case mumu-first --out tmp/shelf-first
& "$pkg/python/python.exe" -B -X utf8 tests/verify_shelf_digits.py --package $pkg --case mumu-last --out tmp/shelf-last
```

`mumu-first` 另行模拟只缺岚心锦服且已补扫两次，执行原生扫描完成节点和错误分支。把重扫和结束位置替换成无输入终点，检查是否明确记录缺失商品、未写完整观测、未重算、未重进扫描。原版会进入重扫节点。新逻辑应经过 `ManualTwoCityBusinessMarketReplanFailed` 到达 `RunManualTwoCityBusinessDone`。这里没有模拟一趟完整跑商。

## 字形来源

`shelf_fields.npz` 保留 2026 年 12 月 23 日历史 PC 和 MuMu 回放的 33 帧、95 个原尺寸 BGR 库存条。每条仅含 X 560–615、Y 底边减 22 至底边加 6 的像素。对应的 `frames` 为脱敏帧名，`bottoms` 为底边坐标，`numbers` 为逐条人工核对的数量。相邻帧可能重复。用于建库的 5 帧、20 个数量见 `tools/extract_shelf_digits.py` 中的 `ROWS`。生成步骤及覆盖范围见[数字识别说明](../../../docs/zh_cn/develop/numeric_recognition.md)。
