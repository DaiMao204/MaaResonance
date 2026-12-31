# 数字与账号识别的回放和维护

入口包括自动采购、手动和自动双城跑商、账号资料读取及营收排行点赞。截图与识别由 Agent 调用框架，字段判断留在 `maa_resonance/logic/`。本次只给买入页商品图标右下角的单批数量加了实图字形检查。UID 和排行榜各自校验，货架模板不用于价格、货仓、钱包或 UID。

## 买入页单批数量

1. 只在已到达买入页的扫描阶段读取。先按名称和行位置找商品，核对未锁定和售罄状态。检查图标数量所用的同一帧。原生识别图像缺失或像素不同就对该帧再读一次列表，整页共享这次结果。
2. 在 1280×720 的 BGR 图像上，`shelf_lot.py` 按卡片白色底边和右侧暗间隔定位 13 像素高的完整数量行。右对齐的五个格子各宽 9 像素。判断连续的有效位、两侧多余笔画、前导零、最佳字形和次佳字形的分差。匹配分数是局部笔画相关程度，不能当作 OCR 置信度。单字库存仍有单独的低库存保护。
3. 对 2 至 5 位数量，`verified_stock_line` 提供形状证据。原有直接识别没有可用候选时，只有未截断、没有相反证据且通过原有规划范围检查的数量才进入整行补读。宽框和第二个左边界都覆盖全部有效位，`only_rec` 的返回框、文字、位数必须一致，分数至少 0.90。重叠裁片总共只计一票。一个几何位置匹配的内部数字不能单独证明整行数量。
4. 页面读数与清晰字形冲突，或同帧商品不符时，阻断按位置补数。最近未解决的冲突在本次扫描内保留，不能用旧配置、理论量或另一轮同位置数字解除。只有后续重新确认同名商品和整行数量才能消除争议。多种裁片互相矛盾时还要求独立来源、宽框检测与整行复读相互印证。
5. 沿用最多两次缺字段补扫。用尽后仍缺必要单批数量时记录城市和商品，转到行情重算失败出口，禁止按交易所入口故障再重进。停止或有未核实交易时不提交本轮扫描结果。扫描完成只代表对应目标字段齐全，不表示已选货、成交或获得物品。

### 从脱敏样本重建

原始样本取自游戏渲染后的 PC 与 MuMu 截图。建库清单由人工读图确定，见 `tools/extract_shelf_digits.py` 的 `ROWS`。当前 5 帧包含 20 个数量、47 个数字，覆盖 0 到 9。使用运行包内的 Python，在仓库根目录运行以下命令。输出先放在独立目录内。

```powershell
New-Item -ItemType Directory -Force tmp/glyph-check | Out-Null
& "$pkg/python/python.exe" -B -X utf8 tools/extract_shelf_digits.py tests/fixtures/numeric_ocr/shelf_fields.npz tmp/glyph-check/shelf_digits.npz
Get-FileHash -Algorithm SHA256 tmp/glyph-check/shelf_digits.npz, maa_resonance/logic/shelf_digits.npz
```

第一个参数也可指向包含对应 `*-shelf.npy` 原始 BGR 帧的目录。仅提交必要的数字裁片、标签和来源说明。生成器校验尺寸、底边、标注与十个数字的覆盖。发布安装脚本 `install_runtime_logic` 复制整个逻辑目录，需要将 `shelf_digits.npz` 与 `shelf_lot.py` 一同打包。更换 NumPy 版本时还应比较两个数组，不能只看压缩文件哈希。

新增版式时先保留失效帧和同类反例。样本应按设备、画面和数量区像素去重，分别记录正确、误读和拒识。用于调阈值的样本不能充当新版本独立准确率测试。参见[货架原图来源和原生回放步骤](../../../tests/fixtures/numeric_ocr/shelf_11.md)。

## 账号 UID

- 主界面与头像抽屉各自识别。主界面快速路径要求读数可信、有本地配置且符合预期账号。无分数、不可用分数或低于 0.95 时转入抽屉确认。主界面的 `UID-` 只用于排除不一致，不能单独选账号。其他无关数字不能降低已识别 UID 的分数。
- `read_drawer_uid` 接收已打开抽屉的一帧。对全部候选和高分候选分别解析，一致且无续位疑点时直接返回。若明确标签和号码之后紧邻单个低于 0.50 的弱数字，`drawer_uid.py` 检查每个框和边界，在同一帧把标签、完整号码和疑似尾位一起复读一次。只有完整标签、数字、区域一致且分数至少 0.95 才确认。保留可能的真实末位，禁止按缓存删除尾数。
- 发生强读数冲突、停止、无法排除缺位或未能返回所需页面时，不绑定账号。采购沿用抽屉入口，跑商和资料读取回到大厅后才使用抽屉读数。不要把账号号段或私人原图放进测试文件。
- `tests/fixtures/numeric_ocr/account_uid.json` 保留脱敏的框和分数。1 月 1 日 PC 抽屉原图未留存。整行复核使用 12 月 30 日 PC、MuMu 原生 OCR 结果模拟当时的尾框情况，详情见样本注释。

## 营收排行榜点赞

从排行页面读取完整的分数，可带帮助图标。只接受已知上限 3 或 4 且当前值不超过上限。满额后停止点赞。非满额时先核对排行榜和全部玩家页签。每次点赞后等待计数增长，旧帧、上限变化、信息矛盾时暂停输入。只处理已识别的奖励弹窗，随后重读。单次最多观察 4 帧，外层最多 8 轮和 2 次翻页，最后一轮不再点赞。到期仍没有满额证据则记录未核实。停止信号优先。

## 回归

```powershell
python -B -m unittest tests.test_shelf_digits tests.test_trade_low_stock tests.test_drawer_uid_evidence tests.test_account_identity_regression tests.test_daily_receipts
python -B -m unittest discover -s tests
foreach ($case in @('december','mumu-first','mumu-last')) {
    & "$pkg/python/python.exe" -B -X utf8 tests/verify_shelf_digits.py --package $pkg --case $case --out "tmp/stock-$case"
}
```

原生回放使用内存控制器，禁止游戏输入。带 `--source` 时切换到当前工作树代码，未带此开关时读取包内代码。对比时使用不同输出目录。原版在首屏漏读 11，末屏的错误商品名反例会返回 116。检查页面结果、错误分支、记录的文件哈希与输入次数，不要把单张静帧通过当作双端业务放行。
