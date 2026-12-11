# M1E 实现接续交接

- 日期：2026-11-13，Asia/Shanghai。
- 当前状态：**实现已落盘，仅无求解器回归通过；新实现尚无任何成功出清证据，M1E 未完成。**
- 用户最新指令：交接工作。本次不再继续安装、修改实现或启动扫描。
- 原 `HANDOFF.md` 保持不变；它描述上一次原型的历史状态。本文件描述本轮实现及验证状态，接手时两份都要读。

## 1. 项目实际位置与工作树

项目实际根目录：`C:\Projects\00_WorkSpace\01_Projects\MakerB`。
会话原先给出的 `C:\Python\MakerB` 不存在，不要在该路径新建一个同名工程。

所有本轮工程改动都在：
`reports/market_mechanism_audit/M1E_local_market_robustness_2026-11-13/`。

最后核查：HEAD 为 `e58c0ff`，没有 commit 或 push。`git status --short`：

```text
?? .agents/
?? .codex/
?? reports/market_mechanism_audit/M1D_local_da_market_2026-11-12/
?? reports/market_mechanism_audit/M1E_local_market_robustness_2026-11-13/
```

`.agents/`、`.codex/` 在本轮开始时已存在；M1D 也是既有未跟踪目录，不是本轮创建。
由于 M1E 尚未跟踪，`git diff` 看不到本轮实现，不能把空 diff 理解成没有修改。

## 2. 用户已明确的范围和选择

完整设计方案在本会话附件：
`C:\Users\26036\.codex\attachments\ac3bdbe9-a66a-467d-bfa1-93f4e5e2fd04\已粘贴的文本.txt`。
用户选择按完整方案补齐 M1E，并随后明确要求实现本会话中的完整计划。

已确定：

1. 在 M1E 隔离原型中补齐量申报、充电报价、相反方向报价、无限进口和经济参数敏感性。
2. 主库存估值采用同日外部末时价，对期初、期末能量用同一价格，配对报价使用同一外部基准。
3. 主实验保留 2.5 MW 出口上限作为研究假设，同时增加取消额外出口上限的配对对照。
4. 标准 IEEE33 与旧 `line50_q2.0` 配对；保留现有负荷映射，不重新缩放。
5. 单日通过后才能扩大到 12 天；12 天通过并明确授权后才能做 53 天全量。
6. M2、生产修改、MATD3 新训练均未批准。M1D 冻结。仅 `near.train`；不读取 Test/Holiday/H2 样本，不写 Replay/checkpoint，不提交或推送。

本轮没有使用此前对话中的第三方 API curl 或密钥，没有向外部模型发送项目资料。

## 3. 已落盘的实现

| 文件 | 实现内容 | 实际验证状态 |
| --- | --- | --- |
| `prototype/local_market_model.py` | 四条96时段量价曲线；充电购买意愿取正项；数量设中标量上界；拒绝旧报价元组；无限进口/出口配置；额外提取网络数组；过滤停运/断开线路；显式释放模型；固定求解器资源参数 | 语法核查；真实导入/建模/求解未通过 |
| `prototype/experiment_spec.py` | 确定性380场景/日/网络；报价边界检查；12天分层抽样；显式配对参照 | 相关无求解器测试通过 |
| `prototype/audit_io.py` | JSON原子替换；流式哈希；每日完整性、失败计数、ZIP哈希/CRC/成员校验；续跑配置一致性；保护目录快照 | 模拟中断和归档测试通过；真实求解归档未测 |
| `prototype/audit_checks.py` | P/Q、负荷、SOC、线路、电压、锥残差、同时充放电及账目检查；库存/成本重估；节点负荷微扰价格验证 | 库存与成本算例测试通过；真实物理/价格检查未测 |
| `prototype/run_m1e_sweep.py` | 单日独立子进程、日内热启动；逐日JSON+ZIP+日志；失败保留；样本与版本冻结；禁止自动重启；阶段门槛 | 启动到依赖导入阶段即失败；尚无成功日 |
| `prototype/make_m1e_tables.py` | 单次运行逐日制表；六张CSV；失败和资格标记；合格配对样本分母；库存/退化敏感性 | NOT_TESTED，无成功输入 |
| `prototype/write_m1e_reports.py` | 按归档和gate生成稳健性与决策报告，明确未完成状态 | NOT_TESTED，未运行 |
| `_make_hash_manifest.py` | 包含价格数据、原型和证据的流式哈希；核对输入与保护目录 | NOT_TESTED，未运行 |
| `prototype/test_m1e_audit.py` | 12项无求解器回归 | PASS，两次运行通过 |
| `cycle_cost_audit.md` | 修正公式、效率损失、库存清仓、盈亏平衡定义；撤回无多日证据的结论 | 源码核对与解析验证；无多日结论 |
| `IMPLEMENTATION.md` | 接口、资源控制、证据、恢复与运行说明 | 文档已写 |
| `runtime_requirements.txt` | 本轮临时运行环境主要依赖 | 尚不完整：缺本轮后来补装的ortools及其附属依赖 |

旧 `m1e_multi_day_robustness.md` 仍是骨架，未被报告生成器更新；
`M1E_decision_report.md` 尚未生成；六张CSV和顶层 `hash_manifest.json` 尚未生成。

## 4. 固定实验定义与科学口径

每个日/网络有380个场景：

| 场景组 | 个数 |
| --- | ---: |
| baseline | 5 |
| fleet | 35 |
| individual | 60 |
| opposed | 30 |
| charge_price | 20 |
| quantity | 30 |
| external_price_baseline / external_price | 10 / 70 |
| quote_limit_baseline / quote_limit | 10 / 70 |
| export_baseline / export | 5 / 35 |

进口容量4、5、6、7 MW及无限；联合放电报价0、25、50、100、150、300、600；
单台50、150、400；任意两台高报价600形成六组相反报价；充电报价0、50、150、300；
充放电申报量分别取额定功率0、0.5、1倍，一次改一个方向。
外部价格乘0.8/1/1.2；报价上限300/600/1500。

退化费率0/50/100/150和五种库存估值是**事后重估**，不是新调度或学习实验。
主库存基准为外部末时价；另有外部日均、零、本节点末时LMP、全网日均LMP。
内生节点价格估值明确单列。

每日证据格式：一个JSON汇总、一个ZIP内含逐场景压缩NPZ、一个worker日志。
中标量、SOC、LMP、节点服务/失负荷、线路P/Q/I²、电压平方、PCC功率和报价曲线归档。
全部数组不跨日积存在父进程中。

物理容差1e-6对应单位；同时充放电用 `max(min(ch,dis))`，单位MW，不能用乘积冒充MW。
价格微扰1e-4/1e-5 MW，光滑点容差 `max(0.1 CNY/MWh, 1%)`；
每个核心基准在峰值进口时段检查Slack与四台储能节点，切换点保留两侧导数。
锥松弛、同时充放电或价格异常会使场景不具备科学结论资格；不得通过擅加整数限制或惩罚项掩盖。

12天只按负荷日期月份分层：7月1、8月3、10月3、11月2、12月3。
各月排序、首尾等距、索引向下取整；实际清单在启动对应运行时冻结。
12天/53天目前都未启动，也没有这些规模的输入输出证据。

## 5. 已执行验证及失败证据

### 5.1 无求解器回归

在项目根目录运行：

```powershell
python -B -m unittest discover -s reports/market_mechanism_audit/M1E_local_market_robustness_2026-11-13/prototype -p test_m1e_audit.py -v
```

结果：`Ran 12 tests ... OK`。此前在临时实现目录也运行过一次，同样通过。
测试覆盖：四曲线/零量、旧接口与非法量价、场景参照与唯一性、分层抽样、库存清仓、
成本重估、效率换算、成功/失败计数、字段与指纹拒绝、ZIP损坏、子进程中断保全、配置变化。
**这些测试不验证真实SOCP约束、LMP提取、制表器或真实断点续跑。**
9个Python文件做过 `ast.parse` 语法核查；并未做全面代码审查。

### 5.2 新单日验证

运行目录：`evidence/smoke/`。
计划覆盖一个授权训练对 `2022-07-23|2025-07-13`、两个网络。

已实际落盘：

```text
evidence/smoke/run_config.json
evidence/smoke/protected_before.json
evidence/smoke/protected_after.json
evidence/smoke/gate.json
evidence/smoke/line50_q2.0/2022-07-23__2025-07-13.log
```

指纹：`2208a4c758c2cfb3e5b3b7d113552bd20cf305a185583f35cee75574481252a5`。

gate实际内容摘要：

```text
passed = false
days = []
expected_day_networks = 2
protected_unchanged = true
reason = RuntimeError: Daily worker exited 1
```

失败调用链：
`local_market_model -> screen_v2_cy_jn_2025 -> grid -> ortools.linear_solver`。
最后一行：`ModuleNotFoundError: No module named 'ortools'`。

**失败发生在模型模块导入阶段，没有建模或出清，更没有生成日JSON/ZIP。**
第二个网络未执行；无12天、53天；不能用此gate谈内存稳健性或物理验收。
`memory_pass=true` 仅是空日列表的默认计算结果，不是测量结论。

## 6. 当前运行环境、已解决和未解决的问题

Python：`C:\ProgramData\anaconda3\python.exe`，3.12.7。
项目 `venv/` 是Linux环境，不能当Windows虚拟环境直接使用。

依赖没有装进系统环境；本轮安装位置：
`C:\Users\26036\AppData\Local\Temp\m1e_runtime`。
临时位置不保证持久，接手时先核实，不可把它当正式可复现环境。

截至交接只读核查，以下分发包存在：

```text
numpy 1.26.4
scipy 1.13.1
pandas 2.2.3
pandapower 2.14.1
gurobipy 13.0.1
psutil 5.9.0
ortools 9.10.4067
absl-py 2.1.0
immutabledict 4.2.1
```

第一次单日失败之后补装了后三项。补装命令在对话中被用户中断，
但交接时重新读取元数据确认包已存在，且 `import ortools` 能定位到临时目录。
**补装后的 `ortools.linear_solver.pywraplp` 导入，以及完整诊断模型导入，未验证。**
不要把顶层包可见等同于其二进制组件可用。

Gurobi曾成功创建并释放空模型，学术许可证当时可用，到期日2027-04-26。
这是空模型许可验证，不是本工程模型求解验证。
`pandapower`在关闭用户包路径后可导入；分发版本2.14.1但模块显示2.14.0，已经观察到，须记录而非擅改版本。

必须注意：未禁用用户包时，用户目录中的较新ortools曾触发Windows DLL错误127。
本轮可用的隔离环境变量如下，尚未证明全部项目导入可用：

```powershell
$env:PYTHONPATH = 'C:\Users\26036\AppData\Local\Temp\m1e_runtime'
$env:PYTHONNOUSERSITE = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
```

新依赖来自外部下载，安装日志提示它们与系统环境中其他包有版本冲突；
由于采用 `--target` 隔离，这不是把系统包替换了，但仍需验证本任务实际导入依赖的闭包。

## 7. 接手必须先审查的实现缺口

这些是尚未处理/验证的具体问题，不是已通过验收的功能：

1. **补齐环境规格**：`runtime_requirements.txt` 没包含后来补装的ortools等。`run_config.runtime.packages` 当前也未记录ortools及传递依赖，原失败配置不能代表补装后的全部环境。建议新建运行目录保存新规格，不覆盖失败证据。
2. **按真正中断处理父子进程**：父进程的异常路径未完整覆盖 `KeyboardInterrupt` 下的子进程终止和回收。本次没有遗留进程，但这项行为没有实现验收，运行长扫描前应补齐并测试。
3. **非基准价格资格**：非baseline场景目前将 `price_pass=True` 并标注未独立探测；表格聚合虽检查配对参照资格，但这不足以证明策略场景的价格可用。接手应明确探测覆盖和资格规则，不能把未测记为已通过。
4. **资格规则与归档验证**：有真实数据后应增加篡改/缺成员/缺价格记录/缺units等端到端测试。目前验证器只检查部分必需字段与汇总计数，不是完整schema证明。
5. **ZIP持久性**：摘要JSON有flush/fsync，ZIP关闭及CRC后执行原子替换，但未显式fsync ZIP。模拟测试验证的是进程中断，不是断电耐久性。
6. **前置gate校验**：扩大规模时检查前置gate状态、输入和原型，但未全面核对前置运行环境、实验配置、完整日期证据与gate一致性。不要手工改gate绕过门槛。
7. **保护快照成本**：目前对src/config/tests/runs/snapshots/policies和M1D所有非缓存文件逐个哈希，约5GB，多次会耗时；本次前后哈希相同。不能因为等待时间长就误判脚本卡死，也不能直接删除保护检查。
8. **局部模型说明过时**：`local_market_model.py`文件头仍沿用旧“三处差异”说明，尚未完整反映量申报和正号充电购买意愿的新语义；以接口实现和IMPLEMENTATION.md为准，需在后续改动时校正。
9. **缺少真实跨模块验收**：制表器、报告生成器、物理检查、价格微扰和npz归档只做了语法核查或部分纯函数算例。它们可能仍有实现缺陷；不能直接从单元测试通过跳到12天。

## 8. 建议接手顺序

1. 读原交接、本文件、`IMPLEMENTATION.md`及用户批准方案；核对git状态和失败gate。
2. 先验证当前隔离依赖能导入 `ortools.linear_solver.pywraplp` 和模型模块，不做扫描；补齐环境规格。
3. 对第7节代码缺口先做小步修复及针对性测试，所有改动留在M1E。
4. 任何原型或环境规格变化后用独立目录，例如 `evidence/smoke_verified/`，保留现有失败目录。不要把已失败run_config中的指纹手工替换为新值。
5. 恢复实验前遵守用户当前交接/停止状态，取得明确继续指令；不得因包已补齐自行重启。
6. 单日归档、物理/价格/账目、六CSV及失败可追溯都通过，再决定12天。物理或数值异常先处理，不扩大。
7. 53天仍须12天通过和明确启动授权；不从本次失败中推断任何多日结论。
8. 有真实证据后生成报告与哈希；目前两项均未执行。

在环境就绪且获准继续时，可参考以下命令；**本交接未执行这些恢复命令**：

```powershell
# From the actual repository root, with the isolated environment variables above.
python -B reports/market_mechanism_audit/M1E_local_market_robustness_2026-11-13/prototype/run_m1e_sweep.py --sample smoke --out reports/market_mechanism_audit/M1E_local_market_robustness_2026-11-13/evidence/smoke_verified
python -B reports/market_mechanism_audit/M1E_local_market_robustness_2026-11-13/prototype/make_m1e_tables.py --run reports/market_mechanism_audit/M1E_local_market_robustness_2026-11-13/evidence/smoke_verified
python -B reports/market_mechanism_audit/M1E_local_market_robustness_2026-11-13/prototype/write_m1e_reports.py --run reports/market_mechanism_audit/M1E_local_market_robustness_2026-11-13/evidence/smoke_verified
python -B reports/market_mechanism_audit/M1E_local_market_robustness_2026-11-13/_make_hash_manifest.py --run reports/market_mechanism_audit/M1E_local_market_robustness_2026-11-13/evidence/smoke_verified
```

## 9. 回滚与临时副本

本轮修改前的五个文件备份在：
`C:\Users\26036\AppData\Local\Temp\m1e_implementation\original\`。
包含 `local_market_model.py`、`run_m1e_sweep.py`、`make_m1e_tables.py`、
`_make_hash_manifest.py`、`cycle_cost_audit.md`。
完整实现暂存副本在同级 `m1e_implementation` 中；工程内M1E文件才是后续工作的主副本。
临时备份不保证长期存在；不要使用 `git reset` 处理未跟踪的M1D/M1E。

## 10. 最后状态与结论纪律

交接前只读进程核查没有发现Python后台进程，因此没有需继续等待的扫描或安装任务。
本轮没有重启单日、12天或53天扫描。

- 实现落盘：是。
- 12项无求解器测试：通过。
- 新实现真实出清：零次成功；导入阶段失败。
- 单日科学验收：未通过。
- 12天及53天：未启动。
- 六CSV、决策报告、最终manifest：未生成。
- 本轮受保护目录前后哈希：相同。
- M2、训练、提交/推送：未执行。

继承的循环成本结论限于源码和解析口径。每交付1 MWh成本为
`r * [1 + 1/(eta_ch*eta_dis)]`，两效率0.92时为`2.18147448r`。
`r*(1/eta_ch + 1/eta_dis)`不是同一分母口径。
任何关于多日稳健性、价格影响力、盈利、网络优劣或物理可行性的结论，都不能从本轮推导。
