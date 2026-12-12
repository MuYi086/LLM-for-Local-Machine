# 文本润色 LoRA 实验

## Purpose

记录离线实验的样本构建、可选导入与预测比较。实验处理纯文本，不提供 HTTP 接口，
不训练语音模型，也不计入统一启动的服务数量。

## 实现依据

- [文本目录说明](../../../model-text/README.md)
- [样本与数据清单](../../../model-text/scripts/training/build_audio_polisher_poc.py)
- [Easy Dataset 导入](../../../model-text/scripts/training/import_audio_polisher_to_easy_dataset.py)
- [训练与预测配置](../../../model-text/training/configs/)
- [预测脚本](../../../model-text/scripts/training/run_audio_polisher_inference.py)
- [结果比较](../../../model-text/scripts/training/compare_audio_polisher_predictions.py)

## Requirements

### Requirement: 按来源隔离样本

构建脚本 MUST 按 Markdown 源文件名划分 train、validation 和 test，使用指定种子分配来源，
同一来源的所有片段 MUST 落入同一集合。生成数据时校验教师输出，并记录数据集信息与来源清单。

#### Scenario: 来源数量不足

- **WHEN** 可供划分的不同源文件名少于三个
- **THEN** 拒绝划分，不用同一故事的不同片段补齐三个集合

#### Scenario: 教师输出异常

- **WHEN** 教师输出为空、疑似 JSON 或长度比例超出校验范围
- **THEN** 校验失败，该结果不能直接作为合格的教师标签

### Requirement: 导入前检查已有条数

可选的 Easy Dataset 导入脚本 MUST 先检查目标条数。空集合允许导入，已有条数等于预期时跳过。
条数相同不能证明内容相同。

#### Scenario: 已有部分数据

- **WHEN** 目标非空且条数与预期不符
- **THEN** 中止并提示人工核对，避免重复导入

### Requirement: 基线与适配器预测使用相同标签

真实训练或预测 MUST 单独安排 GPU，脚本不自动获取服务 GPU 锁。比较脚本 MUST 读取包含
`predict` 与 `label` 的 JSONL，要求两组预测非空、条数相同且教师标签逐行一致。

#### Scenario: 两组标签顺序不同

- **WHEN** 同一行的教师标签不同
- **THEN** 拒绝比较，不输出误配样本的相似度差值

#### Scenario: 比较有效预测

- **WHEN** 基线与 LoRA 预测通过检查
- **THEN** 分别汇总与教师文本的字符相似度和长度比，并计算平均字符相似度差值。该指标不评价音频听感
