# 控制面与 Steam Audio 空间渲染

## Purpose

覆盖 8300 控制面的职责边界（不加载模型、阻塞任务处理方式）、共享 CPU 导出，
以及 Steam Audio 空间渲染的调用方式、对象边界与未实现能力口径。

## 实现依据

- [main/main.py](../../../main/main.py)
- [main/gpu_runtime.py](../../../main/gpu_runtime.py)
- [main/spatial_audio.py](../../../main/spatial_audio.py)
- [main/spatial_schema.py](../../../main/spatial_schema.py)
- [main/spatial_trajectory.py](../../../main/spatial_trajectory.py)
- [main/steam_audio_render.py](../../../main/steam_audio_render.py)
- [main/render_progress.py](../../../main/render_progress.py)
- [docs/spatial-trajectories.md](../../../docs/spatial-trajectories.md)
- [README.md](../../../README.md)
- [model-audio/spatial_steam-audio/](../../../model-audio/spatial_steam-audio/)

## Requirements

### Requirement: 控制面不加载模型

main/ 控制面 MUST 只负责健康/控制、共享上传检查、CPU 导出和空间渲染编排，MUST NOT 加载模型；
主要接口为 `GET /v1/health`、`GET /v1/control`、`POST /v1/audio/export`、
`POST /v1/audio/spatial/render`。

#### Scenario: 诊断请求

- **WHEN** 客户端调用控制面诊断接口
- **THEN** 两个 GET 路由返回相同结构，含 CUDA 可见性、存储容量、导出与渲染配置，不触发推理

### Requirement: 单轨导出与对象渲染区分输入

两个 POST 路由 MUST 接受 `profile`（standard、balanced、immersive，默认 balanced）与
`output_format`（wav、mp3，默认 wav）。单轨导出使用 multipart 的 `audio`，默认上限 512 MiB。
对象渲染使用 `manifest` 与重复的 `assets`，默认最多 500 个资产，合计上限 2 GiB。

#### Scenario: 共享 CPU 导出

- **WHEN** 客户端请求 `POST /v1/audio/export`，可传 `profile=standard` 与 `output_format`
- **THEN** CPU 导出 48 kHz 音频，返回 `X-Audio-Sample-Rate`、`X-Audio-Profile` 和 `X-Audio-Format`，不做对象定位

#### Scenario: 上传与对象引用不一致

- **WHEN** 资产文件名重复，或上传与 Manifest 引用的文件名集合不一致
- **THEN** 返回 422，集合不一致时列出 `missing` 和 `unused`。超过资产数量或总字节上限返回 413

### Requirement: 阻塞任务不进入事件循环

阻塞锁、subprocess 和网络任务 MUST 使用同步路由或线程池，MUST NOT 阻塞异步事件循环。

#### Scenario: 渲染期间到达轻量请求

- **WHEN** 空间渲染或导出阻塞任务执行中
- **THEN** 健康检查等轻量请求仍可及时响应

### Requirement: Steam Audio 按需调用且不取 GPU 锁

Steam Audio renderer 由控制面按需调用，MUST NOT 作为 HTTP 服务暴露；它是使用仓库外 Steam Audio
SDK 与动态库的 C++17 CPU renderer，MUST NOT 获取 GPU 锁。

#### Scenario: 发起空间渲染

- **WHEN** 客户端调用 `POST /v1/audio/spatial/render`
- **THEN** 控制面调用 CPU renderer 并回报进度，GPU 队列不出现该渲染的锁请求

### Requirement: 正式路径保留对象边界

Steam Audio 正式 balanced/immersive 路径 MUST 保留对象边界，使用 Manifest v1 和重复 assets
字段，每个 `asset_filename` MUST 与一个上传文件对应；renderer 逐对象应用 Direct Effect 与双耳
HRTF，生成 48 kHz 双声道 pre-master，MUST NOT 在浏览器预混。multipart 中 Manifest 的大小上限
由 `STEAM_AUDIO_RENDER_MAX_MANIFEST_BYTES` 控制，默认为 8 MiB；超过时 MUST 返回 413。

#### Scenario: 提交多对象场景

- **WHEN** 场景 Manifest 包含多个对象与重复 assets 字段，且文件名一一对应
- **THEN** renderer 按对象边界应用 Direct Effect 与 HRTF 渲染，不把对象预先混合成单轨

### Requirement: pre-master 后只允许响度归一与编码

Steam Audio pre-master 之后 MUST 只允许 loudnorm/编码；MUST NOT 叠加 Haas/aecho 等后处理效果。

#### Scenario: 导出阶段处理

- **WHEN** 渲染产物进入导出
- **THEN** 导出链只执行 loudnorm 与编码，不追加效果器

### Requirement: 未实现能力不写入可用口径

diffuse、非 none 遮挡和几何反射尚未实现；保留的语义字段 MUST NOT 被描述为可用能力。

#### Scenario: 请求未实现的遮挡语义

- **WHEN** 对象使用 `mode=diffuse` 或 `occlusion` 不是 `none`
- **THEN** Manifest 校验返回 422，不进入 renderer

### Requirement: 空间任务进度按 job_id 轮询

渲染请求可携带 `job_id` 用于轮询 `GET /v1/audio/spatial/render/progress/{job_id}`；进度快照 MUST
只保留在当前控制面进程内存中，成功或失败终态默认保留一小时。job_id MUST 为 符合 `^[A-Za-z0-9][A-Za-z0-9._-]{7,79}$` 的标识，重复提交或非法 ID MUST 被拒绝；进度 MUST 单调递增且终态不可回退，未知或过期任务 MUST NOT
返回伪造快照。

#### Scenario: 轮询长任务进度

- **WHEN** 客户端以合法 job_id 查询进行中的渲染任务
- **THEN** 返回当前阶段、进度与消息，超过终态保留期或查询未知任务返回 404

#### Scenario: 重复或非法 job_id

- **WHEN** job_id 格式非法或在保留期内已存在
- **THEN** 非空非法 ID 返回 422，重复 ID 返回 409。未提供 ID 时由服务生成，成功响应通过 `X-Spatial-Job-ID` 返回

### Requirement: 空间轨迹合同以文档为准

空间轨迹的坐标系、时间语义与六类轨迹 JSON 合同 MUST 以
[spatial-trajectories 文档](../../../docs/spatial-trajectories.md) 为准；实现变化时同步该文档。

#### Scenario: 轨迹校验

- **WHEN** 渲染请求携带轨迹 JSON
- **THEN** 控制面按文档合同校验并返回进度或明确的校验错误
