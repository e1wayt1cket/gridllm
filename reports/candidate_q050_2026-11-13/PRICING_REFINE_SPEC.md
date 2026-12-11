# 条件价格精度复核

第一次数值重试已提取LMP，但锥紧性残差1.7376e-6超过既有1e-6门槛，故保持失败与无结算。再用两组更重视数值的设置复核相同模型：BarQCPConvTol=1e-9、NumericFocus=3、ScaleFlag=2；若仍失败，再用BarQCPConvTol=1e-10、NumericFocus=3、ScaleFlag=2、Presolve=0、BarHomogeneous=1。模型输入、方向、目标、物理和价格门槛均不改；每次120秒。第一组有LMP且物理通过后即执行原微扰/空闲方向门槛，不因价格失败继续挑数值设置。

精度复核单独保存在pricing_refine。原pricing_retry、初次定价及八场景证据保留。若两次均失败或价格门槛不通过，结束并明确不结算。
