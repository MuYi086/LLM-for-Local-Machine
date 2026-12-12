# 上传、原子提交与保留策略

## Purpose

覆盖 `llm_local_runtime` 共享包的流式上传、校验、SHA-256 与原子提交，客户端路径标识的边界，
运行数据默认目录，以及保留策略的安全约束。

## 实现依据

- [llm_local_runtime/src/llm_local_runtime/storage.py](../../../llm_local_runtime/src/llm_local_runtime/storage.py)
- [llm_local_runtime/src/llm_local_runtime/gpu.py](../../../llm_local_runtime/src/llm_local_runtime/gpu.py)
- [main/storage_maintenance.py](../../../main/storage_maintenance.py)
- [AGENTS.md 存储与提交约束](../../../AGENTS.md)
- [README.md 存储与清理](../../../README.md)

## Requirements

### Requirement: 上传流式暂存并原子提交

共享音频上传 MUST 经 `stage_audio_upload` 校验扩展名和声明的内容类型，按块写入临时文件并计算 SHA-256。
暂存与持久化是两个步骤，临时推理输入 MUST NOT 自动提交到长期存储。

#### Scenario: 提交合法上传

- **WHEN** 调用方显式调用 `commit_plain_upload` 提交已暂存文件
- **THEN** 按目标路径加跨进程锁，已有目标先移到备份，再用 `os.replace` 发布完整文件，成功后移除备份

#### Scenario: 暂存或校验失败

- **WHEN** 暂存过程中断或校验不通过
- **THEN** 已暂存内容被清理，不产生可见的提交结果

### Requirement: 客户端路径只是逻辑标识

客户端提供的 `full_path` MUST 视为逻辑标识；服务 MUST NOT 直接按该值读取服务器任意路径。

#### Scenario: 客户端只提供路径

- **WHEN** 客户端在要求上传音频的接口仅提供 `full_path`
- **THEN** 该字段不能替代必填文件，当前接口不提供按路径或摘要查找历史上传的能力

#### Scenario: 伪造或越界的路径标识

- **WHEN** `full_path` 指向存储目录之外或格式非法
- **THEN** 服务不读取目标路径，也不将该字段解析为本机文件

### Requirement: 共享包保持依赖边界

`llm_local_runtime` MUST NOT 导入 FastAPI、Torch 或模型包；由维护中的 uv 项目以 editable
依赖引用。

#### Scenario: 引入违规依赖

- **WHEN** 该包新增对 FastAPI、Torch 或任一模型包的导入
- **THEN** 依赖边界被破坏，审查不通过，需改为在调用方实现相关逻辑

### Requirement: 运行数据目录职责固定

默认目录 MUST 保持：VoiceDesign 音色位于 `storage/timbre/`；控制面与服务临时文件位于
`$RUNTIME_CACHE_DIR`；FLUX 编辑上传临时目录为 `$RUNTIME_CACHE_DIR/sdcpp_uploads` 且请求结束后删除；
新增 audio.cpp API MUST NOT 长期保存上传或输出。

#### Scenario: 请求级临时文件

- **WHEN** 图片编辑或音频处理请求产生临时上传
- **THEN** 临时内容写入 `$RUNTIME_CACHE_DIR` 下的专用目录并在请求结束后删除

#### Scenario: 真实模型样例输出

- **WHEN** 执行真实模型串行验证
- **THEN** 样例写入运行数据目录（如 `storage/llm_tests/`、`storage/audio_cpp_tests/`），不提交进仓库

### Requirement: 保留策略默认关闭且可预览

保留策略 MUST 默认关闭；显式设置时 MUST 先预览清理计划再执行；实现 MUST NOT 删除用户上传、
历史运行数据、策略范围外的生成结果或目录。

#### Scenario: 启用保留策略

- **WHEN** 部署显式配置保留策略
- **THEN** 默认仅预览。运维人员确认后显式使用 `--apply`，脚本按当时的目录内容重新计算计划

#### Scenario: 同时配置时间与容量上限

- **WHEN** 匹配文件总大小超过上限，同时有文件超过保留时长
- **THEN** 按修改时间从旧到新选择过期文件或剩余总量超限时的文件，不递归扫描子目录

#### Scenario: 预览后执行清理

- **WHEN** 显式设置 `STORAGE_RETENTION_HOURS` 或 `STORAGE_RETENTION_MAX_BYTES`
- **THEN** 先以 `uv run --project main --locked python main/storage_maintenance.py` 预览计划，确认后才传 `--apply`；脚本只匹配
  音色目录下的 `qwen3-tts-voicedesign-*.wav` 和 `qwen_voicedesign_*.wav`，不触及其他运行数据
