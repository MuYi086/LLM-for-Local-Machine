# MOSS 与 FLUX.3 Klein 图片服务

## Purpose

覆盖 stable-diffusion.cpp 两个图片 API（8501/8502）的生成参数与默认值、上传与临时文件处理、
按请求启动的 CLI provider 边界，以及隔离恢复入口。

## 实现依据

- [inference_gateway/src/inference_gateway/sdcpp/execution.py](../../../inference_gateway/src/inference_gateway/sdcpp/execution.py)
- [inference_gateway/src/inference_gateway/sdcpp/worker.py](../../../inference_gateway/src/inference_gateway/sdcpp/worker.py)
- [scripts/sdcpp/manager.py](../../../scripts/sdcpp/manager.py)
- [model-image/MOSS-Image-SFT-Q8_0/main.py](../../../model-image/MOSS-Image-SFT-Q8_0/main.py)
- [model-image/FLUX-3-Image-Klein-GGUF-Q8/main.py](../../../model-image/FLUX-3-Image-Klein-GGUF-Q8/main.py)
- [sdcpp/manifests/models.json](../../../sdcpp/manifests/models.json)
- [sdcpp/manifests/versions.json](../../../sdcpp/manifests/versions.json)
- [docs/sdcpp-runtime.md](../../../docs/sdcpp-runtime.md)
- [MOSS 请求与响应](../../../model-image/MOSS-Image-SFT-Q8_0/service.py)
- [FLUX 请求与编辑上传](../../../model-image/FLUX-3-Image-Klein-GGUF-Q8/service.py)
- [CLI 参数校验与构造](../../../inference_gateway/src/inference_gateway/sdcpp/models.py)

## Requirements

### Requirement: 直连图片 API 单图响应

两个文生图接口 MUST 只接受 `n=1`、`response_format=b64_json`，成功时在 JSON 的
`data[0].b64_json` 返回 PNG 的 Base64 编码。宽高均须为 16 的正整数倍且各不超过 1024，
`steps` 范围为 1–50，`cfg_scale` 范围为 0–30。

#### Scenario: 请求多图或尺寸越界

- **WHEN** 直连接口收到 `n=2` 或 `size=1032x1024`
- **THEN** 返回 422。网关的多图调用方式见 [Easel 网关](../easel-bridge-gateway/spec.md)


### Requirement: MOSS-Image-SFT 文生图合同

MOSS-Image-SFT API（8501，`POST /v1/openmoss/MOSS-Image-SFT-Q8_0`）MUST 固定使用
text-to-image、官方 tokenizer，默认 1024×1024、20 步、CFG 3；请求 MUST 在共享 GPU 锁内生成单张 PNG；
worker 未确认退出时 MUST 保留 quarantine。

#### Scenario: 正常文生图请求

- **WHEN** 客户端提交文生图请求
- **THEN** 服务在 GPU 锁内生成单张 PNG 并返回，生成完成后 worker 可确认退出

#### Scenario: worker 退出未确认

- **WHEN** 生成后无法确认 CLI worker 进程退出
- **THEN** 服务保留 quarantine 标记，后续 GPU 请求被阻止

### Requirement: FLUX.3 Klein 默认参数与编辑路由

FLUX.3 Klein API（8502，`POST /v1/openblack-forest-labs/FLUX-3-Image-Klein-GGUF-Q8` 与 `/edit`）
MUST 使用 1024×1024、16 步、CFG 1.0、Euler 和 CPU offload 默认值；编辑路由接收 PNG/JPEG
multipart 上传，默认上限 64 MiB，按块暂存到 `$RUNTIME_CACHE_DIR/sdcpp_uploads` 并在请求结束后删除。

#### Scenario: 编辑请求

- **WHEN** 客户端上传不超过上限的 PNG/JPEG 并请求编辑
- **THEN** 上传按块暂存到 `sdcpp_uploads`，生成完成后临时文件被删除

#### Scenario: 上传超限或格式不受支持

- **WHEN** 编辑字段 `image` 超过配置上限，或文件签名与声明的 PNG/JPEG 类型不符
- **THEN** 超限返回 413，格式不符返回 415，清理暂存文件

### Requirement: 参考图仅由清单配置

FLUX 编辑 MUST 按清单的 `runtime.image_to_image_flag=ref-image` 传入 `--ref-image`。
通用 provider 对 image-to-image 任务默认使用 `--init-img`，文生图不得带参考图。

#### Scenario: 清单未配置参考图

- **WHEN** 已支持 image-to-image 的模型未覆盖 `image_to_image_flag`
- **THEN** 构造 CLI 参数时使用 `--init-img`，不自行切换到 `--ref-image`

### Requirement: CLI provider 按请求启动且预检完备

inference_gateway.sdcpp MUST 作为按请求启动的 sd.cpp CLI provider 运行，无 HTTP 端口；
`sdcpp/manifests/` MUST 记录外部版本与 MOSS、FLUX.3 Klein 清单；`scripts/sdcpp/manager.py`
负责本机状态、预检和生成，预检包括 sd.cpp 可执行文件摘要与各模型组件核验。

#### Scenario: 启动预检

- **WHEN** start.sh 或 manager 执行预检
- **THEN** sd.cpp 可执行文件摘要与清单声明的模型组件一致才继续，否则启动失败

#### Scenario: 区分状态查询与制品核验

- **WHEN** 执行 `scripts/sdcpp/manager.py status` 或 `validate`
- **THEN** `status` 展示清单 commit 且 `binary_digest_checked=false`，不证明二进制来源。
  `validate` 检查配置的 SHA-256 和组件文件，摘要不符即失败，成功也不代表已验证推理

### Requirement: 隔离恢复统一入口

CLI provider 的隔离恢复 MUST 按 PID/starttime 与进程组核验，并统一使用既有
`scripts/localai/recover_quarantine.py` 入口。

#### Scenario: 需要恢复隔离

- **WHEN** CLI worker 异常退出且状态待确认
- **THEN** 维护者通过 `recover_quarantine.py` 核验进程身份后解除隔离，不使用第二套工具

### Requirement: 视频模型不得描述为可用

视频模型尚未接入当前启动项；规格与文档 MUST NOT 将其描述为当前可用能力。

#### Scenario: 询问视频生成能力

- **WHEN** 客户端或文档引用视频模型
- **THEN** 当前能力口径不包含视频生成，历史源码只作归档说明
