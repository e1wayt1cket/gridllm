# 最新负荷与物理基线交接

2026-11-13。当前数据单元和标准网络负荷诊断已经完成，尚未进入新市场出清。统一入口：[筛选结果](RESULTS.md)、[物理结果](PHYSICS_RESULTS.md)、[整合方案](../../docs/2026-11-13-local-da-market-integrated-plan.md)。

最新用户授权为开始执行整合方案中的新负荷筛选，允许在保持约3.7 MW和不缩放的前提下适当放宽其他组成要求。约3.7按同时日峰值3.715 MW±5%解释，不能事后放宽。全部33网络母线保留，32个负荷母线优先真实来源，四储能独立运营、不做聚合商，充放电互斥不采用二元储能变量，标准R/X不调。旧M1D/M1E目录和正式训练协议未改。

已交付固定32表计、32不同用户、13行业的接线；零基母线1—32分别接入一个来源，0负荷为零。仅使用`near.train`53个日期制定和检查规则。R0/R1在盘点池及一用户一表计约束下无法保留53日和32节点；R2补充搜索在9个生成候选之间选中12月22日集合，固定接线后保留12月18、22、25日。峰值分别3.5402319、3.7150003、3.7338155 MW，其余40日缺合格来源、10日峰值超范围，全部报告。未宣称穷举或日期覆盖全局最优。

数据目录：`evidence/selection_extended/`是最新交付，`evidence/selection/`是保留的首轮1日方案。来源池`evidence/source_pool/`包含4432个训练表计日。原始工作簿逐点独立复核96个表计日、9216点最大差值0，结论`PASS_DATA_ONLY`。最新复核为`evidence/verification_final.json`；`verification.json`为首次历史复核，脚本哈希不同，勿混用。源数据单位为既有项目裁定`unit_basis_ruling`，未外部认证；无实测Q。

原生case33bw负荷AC诊断：3日各96时段全部收敛，但最低电压0.867264、0.831817、0.880884 pu，不满足0.93下限。原生静态参考最低0.913090 pu，同样低于该下限。未调网络、Slack或补偿；Q按各母线原生Q0/P0假设。本单元未接入风光和储能，不能据此宣布最终市场不可行，也不能把收敛当电压通过。`evidence/physics/verification.json`已校验全部288时段并从原生网络复现三个最差时段，误差0。热限未获得可信物理证据，未作拥塞结论。

隔离运行环境`output/runtime/load_market_20261113/`已安装；完整锁文件`evidence/runtime/requirements_locked.txt`。默认Python的NumPy2.4.2用于筛选，隔离环境NumPy1.26.4用于pandapower2.14.1潮流。默认matplotlib存在ABI冲突，未生成图，已导出CSV。

Gurobi13.0.1连续互补微型探针已OPTIMAL、0声明整数变量。沙箱账号不匹配授权，必须通过系统提权在真实用户上下文运行依赖该授权的求解命令；没有改授权文件。`probe_solver.py`对应成功证据`evidence/runtime/solver_user_probe.json`。微型探针不等于完整96时段出清成功。

可重复核查：

```powershell
python -B -m unittest discover -s reports/load_selection_2026-11-13/prototype -p test_selection_contract.py -v
python -B reports/load_selection_2026-11-13/prototype/verify_selection.py
output/runtime/load_market_20261113/Scripts/python.exe -B reports/load_selection_2026-11-13/prototype/verify_physics.py
```

4项关键约束测试通过，数据与AC独立计算复核通过。提取、搜索、潮流构造脚本拒绝覆盖证据；再次构造须使用新证据根目录。两项复核脚本允许重复核对但拒绝不同结果覆盖。未运行生产回归、市场扫描或新训练；未改`src/`、配置、旧冻结数据，未提交或推送。CSV受仓库全局忽略规则影响，交付均实际保存在工作区，应按清单备份，不能用git空diff判断不存在。

下一单元必须先检查同一冻结负荷和标准网络接入声明风光、四个独立ESS之后的物理可行性、SOC和Q能力，再进行连续非凸互斥及方向条件价格资格验收。正式江苏现货条款仍未取得最新正式原件；不能将审议稿限价冒充现行规则。M2生产迁移、12/53日市场扩展和新训练仍无本轮通过证据，不自动启动。
