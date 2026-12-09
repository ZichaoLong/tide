# 当前待办

R3 的正式训练、独立确认及两站合并已完成。[结案分析](reports/r3-stage-b-results.md)

下一次使用目标算力时，从当前累计程序开一小批。在两个不同宿主用同一个新轮名执行 `check-share`，保留一行 PASS 或具体失败。在真实获配卡上运行一个代表任务，检查设备发现、算子、HBM 及实际检查点耗时。中断后由替代实例续跑，挂载机核对一行状态和紧凑结果。多 UID 协作时同时核对现场组映射。[现场操作卡](remote-site.md) · [本机已验证的范围](remote-site-validation.md#cumulative-002)
