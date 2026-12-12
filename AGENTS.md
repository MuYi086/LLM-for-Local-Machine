# 仓库开发指南

## Music Postprocessing Rules

### Skill routing

- audio-analyzer：仅负责音频分析，输出 JSON，不修改源音频。
- mix-engineer：仅负责分轨 EQ、动态处理和混音，不执行最终母带标准化。
- mastering-engineer：唯一负责最终母带、响度及峰值控制。
- ffmpeg-skill：仅负责音频裁剪、探测、格式转换和通用导出，不接管混音与母带任务。
- music-evaluate：仅负责质量评估和生成报告，未经明确授权不得重新处理音频。
- batch-processor：负责批量任务执行，不决定音乐处理策略。

### Execution rules

1. 输入源文件只读，每个阶段写入独立输出目录；前一阶段验证后才能执行下一阶段。
2. 同一任务不得由两个 Skill 重复执行响度归一化。
3. 禁止多个进程同时写入同一输出文件。
4. 默认不并行执行多个 GPU 音频模型；全部阶段完成后执行最终质量检查。
5. 不得把 AI 分离的估计分轨当作原生录音分轨。

## 协作与需求工作流

### 协作原则

- 中文优先（见 [CONSTITUTION.md](CONSTITUTION.md)）；代码标识符、命令、路径、API 字段和第三方专有名词保留英文。
- 项目事实以当前源码、清单和构建脚本为准；文档与实现冲突时，先核对实现，再更新文档。服务数量、
  路由和端口口径由 `scripts/check_service_inventory.py` 在质量门禁中强制核对。
- 先阅读相邻实现和既有文档再修改；保持最小改动，不重构无关代码，不覆盖用户已有变更。
- 大型功能（新增模型服务、修改服务合同或端口、启动/隔离机制变更）必须先有规格与计划；普通修复
  和小改动可直接实施，但要说明关键假设并提供可验证结果。
- 不主动提交、推送或调用外部生产系统；涉及真实 GPU 推理的验证单独串行安排，不并入无模型门禁。

### 需求分级

| 类型 | 做法 |
| --- | --- |
| 局部修复、文案、配置微调 | 直接修改并验证，不建 change。 |
| 新增模型 API、修改服务合同或端口 | 建立 OpenSpec change：proposal 确认范围与依据，design 对齐清单与 runtime 约束，tasks 拆分实现与验证，verification 记录实际结果。 |
| 启动编排、GPU 锁、隔离恢复等高风险机制变更 | 规格先行：先确认关键规则与副作用，按风险制定规格与验收方案，再实施。 |

### 不确定事项

| 状态 | 处理 |
| --- | --- |
| 已确认 | 记录来源（代码、清单、实测报告），作为实现与验收依据。 |
| 临时假设 | 标记假设及影响，实现保持可调整，不写入主规格。 |
| 待对齐 | 记录责任方与临时处理，推进无依赖的任务。 |
| 硬阻塞 | 暂停依赖该决定的任务；不得自行编造模型能力、上游契约或硬件行为。 |

需要跟踪时在当前 change 的 verification.md 中用表格记录未决事项；确认后记录结果、来源和日期，
并同步受影响的文档与规格。

### 验证与收敛

- 修改分三层验证：静态核对（`bash -n`、Ruff、能力清单校验、服务口径校验）、无模型回归
  （`uv run --project qa --locked python -m unittest discover -s tests -v`）、真实模型验证（单独串行执行，
  样例入口见「安装、启动与验证」）。
- verification.md 严格区分以上三层；无模型测试通过不代表真实模型验证完成，未验证项不得勾选。
- 行为或契约变化后同步 README、AGENTS.md、`localai/manifests/capabilities.json` 与对应规格；
  归档前核对全部任务与验证记录，无法完成的真实模型验证明确列为未完成。

### 规格与经验沉淀

- 能力基线规格见 [openspec/specs/](openspec/specs/)，源码归属矩阵见 [openspec/coverage.md](openspec/coverage.md)，
  change 流程与归档规则见 [openspec/README.md](openspec/README.md)。
- 已验证、可复用的经验沉淀在 [docs/agent-memory/index.md](docs/agent-memory/index.md)；只记录确认过
  且有来源的结论，不保存敏感信息或未确认假设。
- 需求分级、临时契约与验证回写的具体操作见 [开发工作流](docs/dev-workflow.md)。`docs/superpowers/` 与
  `.superpowers/sdd/` 是既有 SDD 历史记录，不据此推断当前接口；新工作统一使用 OpenSpec change。

## Graphify 使用规则

- 跨模块需求分析、架构理解和重构前，优先查询 `Graphify`。
- 用图谱定位源码，不把图谱当成源码的替代品。
- 修改前必须阅读相关源码，验证实际调用关系。
- 小型局部修改无需强制查询图谱。
- 图谱过期或查询失败时，回退到常规代码检索。
- 需求规范和验收标准仍以 `OpenSpec` 为准。
- 每次迭代完成后按需更新图谱。

## 项目范围和服务

仓库维护十五个音频模型服务、MOSS 与 FLUX.3 Klein 两个图片 API、
一个轻量控制面、Steam Audio CPU renderer 和 Easel/OpenCode API bridge。start.sh 管理十九个 HTTP 进程；
LocalAI 固定版本由 scripts/localai/manager.py 在 127.0.0.1:8400 单独管理，不计入上述进程数；
Steam Audio renderer 由控制面按需调用，
不是 HTTP 服务。十四个 audio.cpp 服务共用一个轻量 uv 项目，避免重复安装 Torch 和 Python 推理依赖。

| 服务 | 默认端口 | 主业务接口 | 职责 |
| --- | ---: | --- | --- |
| main/ 控制面 | 8300 | GET /v1/control；POST /v1/audio/export；POST /v1/audio/spatial/render | 诊断、共享音频处理和空间导出 |
| model-image/MOSS-Image-SFT-Q8_0/ | 8501 | POST /v1/openmoss/MOSS-Image-SFT-Q8_0 | stable-diffusion.cpp CUDA 文生图 |
| model-image/FLUX-3-Image-Klein-GGUF-Q8/ | 8502 | POST /v1/openblack-forest-labs/FLUX-3-Image-Klein-GGUF-Q8；POST /v1/openblack-forest-labs/FLUX-3-Image-Klein-GGUF-Q8/edit | stable-diffusion.cpp CUDA 文生图与参考图编辑 |
| design_qwen3-tts-1.7b-voicedesign/ | 8301 | POST /v1/qwen/Qwen3-TTS-1.7B-VoiceDesign | 文本音色设计与 TTS |
| tts_confucius4-tts/ | 8331 | POST /v1/netease/Confucius4-TTS-GGUF | 参考音频克隆 |
| tts_indextts2.5/ | 8312 | POST /v1/indexTeam/IndexTTS2.5-GGUF | 参考音频克隆 |
| gen_midashenglm/ | 8341 | POST /v1/mi/MiDashengLM-Gen-GGUF | 文本提示音频生成 |
| asr_qwen3-1.7b/ | 8321 | POST /v1/qwen/Qwen3-ASR-1.7B-GGUF | 语音转写 |
| tts_qwen3-1.7b-base/ | 8311 | POST /v1/qwen/Qwen3-TTS-12Hz-1.7B-Base-GGUF | 参考音频克隆 |
| vc_seed-vc/ | 8342 | POST /v1/SeedVC/SeedVC-MLX-GGUF | 音色转换 |
| gen_stable-audio-3-small-sfx/ | 8343 | POST /v1/stabilityai/Stable-Audio-3-Small-SFX-GGUF | 音效生成 |
| Stable-Audio-3-Medium-GGUF/ | 8314 | POST /v1/stabilityai/Stable-Audio-3-Medium-GGUF-f16 | 文本提示音频生成 |
| MOSS-SoundEffect-v2-GGUF/ | 8315 | POST /v1/openmoss/MOSS-SoundEffect-v2-GGUF-f16 | 文本提示音效生成 |
| tts_voxcpm2/ | 8313 | POST /v1/OpenBMB/VoxCPM2-GGUF | TTS、音色设计和可选参考克隆 |
| BS-RoFormer-ep368-GGUF/ | 8344 | POST /v1/audio-cpp/BS-RoFormer-ep368-GGUF | 人声与伴奏源分离，返回全部 WAV stems ZIP |
| Qwen3-ForcedAligner-0.6B-GGUF/ | 8345 | POST /v1/audio-cpp/Qwen3-ForcedAligner-0.6B-GGUF | 已知逐字稿的词级时间对齐 JSON |
| Mel-Band-RoFormer-GGUF/ | 8346 | POST /v1/audio-cpp/Mel-Band-RoFormer-GGUF | 音乐源分离，返回全部 WAV stems ZIP |
| HTDemucs-GGUF/ | 8347 | POST /v1/audio-cpp/HTDemucs-GGUF | 多声部音乐分离，返回全部 WAV stems ZIP |
| spatial_steam-audio/ | 无 HTTP 端口 | 由 8300 控制面调用 | C++17 CPU 空间 renderer |
| easel_bridge/ | 8500（仅 127.0.0.1） | GET /v1/models；POST /v1/images/generations、/v1/audio/speech | Bearer 鉴权及 OpenAI-compatible 路由代理；只调用现有模型 API |

文档按源码描述已接入的接口，不把上游 family 声明等同于模型能力。项目介绍、部署和 API 示例见
[README.md](README.md)。GGUF 文件名、环境变量、LocalAI model ID、family/task、路由与端口以
[audio-cpp-models.json](localai/manifests/audio-cpp-models.json) 为准；服务数量与端口口径由
`scripts/check_service_inventory.py` 核对，文档落后于清单会在质量门禁失败。

Easel bridge 必须只监听 loopback，启动时必须设置至少 32 字节的随机 `EASEL_BRIDGE_API_KEY`；严禁匿名运行或把该 Key 转发到上游。
图片与语音请求只转发给既有 MOSS、VoxCPM2 API，不得直接加载模型或绕过共享 GPU 锁。
路由与兼容限制见 [Easel 网关说明](docs/easel-bridge.md)。

## 目录职责和运行环境

- main/main.py 负责健康/控制、共享上传检查、CPU 导出和空间渲染编排，不加载模型。
- llm_local_runtime/ 是轻量共享包，负责流式上传、引用、原子提交、容量/保留策略和 GPU 锁；不得导入
  FastAPI、Torch 或模型包。由维护中的 uv 项目以 editable 依赖引用。
- inference_gateway/ 只依赖标准库与 llm_local_runtime，负责 LocalAI provider、GPU 锁执行、backend
  shutdown 和 quarantine。backend 停止无法确认时必须保留锁旁的 .quarantine 标记；仅用
  scripts/localai/recover_quarantine.py 在确认进程组和 loopback API 退出后解除隔离。
- inference_gateway.sdcpp 提供按请求启动的 sd.cpp CLI provider；sdcpp/manifests/ 记录外部版本与 MOSS、FLUX.3 Klein 清单。
  scripts/sdcpp/manager.py 负责本机状态、预检和生成；model-image/ 下的两个服务分别提供 8501 与 8502 图片 API。
  视频模型尚未接入当前启动项。
  CLI 无 HTTP 端口，隔离恢复按 PID/starttime 与进程组核验，统一使用既有 recover_quarantine.py 入口。
- model-audio/audio_cpp_runtime/ 是十四个 audio.cpp 模型 API 的共享轻量 uv 项目，不安装 Torch。各模型目录的
  main.py 只从清单选择对应的共享服务合同。
- scripts/localai/manager.py 管理裸机 LocalAI/audio.cpp 固定版本、十五个 GGUF 候选和宿主生命周期；不使用 Docker。
- model-audio/spatial_steam-audio/ 使用仓库外 Steam Audio SDK 与动态库，是 CPU renderer，不获取 GPU 锁。
- qa/ 是无模型测试和 Ruff 项目；scripts/quality_gate.sh 与 CI 共用质量门禁。
- model-text/scripts/training/、model-text/training/configs/ 是纯文本润色 LoRA 实验，不是语音模型训练或 HTTP 服务。
- model-video/ 保留已退役视频模型源码和历史说明，不属于当前启动项或质量门禁。
- 历史报告、任务和方案只记录当时状态，不据此推断当前接口。

## 安装、启动与验证

部署使用 Linux、Python 3.12.13、uv、FFmpeg/ffprobe、CUDA/NVIDIA 驱动及固定版本 LocalAI/audio.cpp。
统一启动依赖 setsid、进程组信号和 fcntl.flock；renderer 构建需要 CMake 3.17+ 和 C++17。

准备权重和仓库外 LocalAI/backend 后，执行 uv sync --project <dir> --locked。维护中的 Python 环境为
main/、VoiceDesign 独立项目、model-audio/audio_cpp_runtime/ 和 qa/。依赖变化后在对应项目执行
uv lock，提交 pyproject 与锁文件，并用 uv lock --check 验证。

十五个音频模型服务全部通过 LocalAI/audio.cpp 推理，其中 VoiceDesign 使用独立 uv 项目、其余十四个共用
audio_cpp_runtime。模型权重和仓库外二进制不提交。各服务默认参数由环境变量覆盖，运行中进程须重启才会采用新默认值。

bash start.sh 自动读取 `.env.easel-bridge`，校验网关 Key，再检查全部十九个 HTTP 端口、sd.cpp 可执行文件摘要和 MOSS、FLUX.3 Klein 各自四个模型组件，注册十五个 LocalAI 候选并执行 readiness
预检，再启动控制面和全部 API。任一服务退出时清理全部服务进程组。使用 Ctrl+C 等待正常退出；
若 GPU 隔离状态不能确认，保留 quarantine 标记并按恢复流程处理。

无模型质量门禁（含服务口径与能力清单校验）：

~~~bash
bash -n start.sh
bash scripts/quality_gate.sh
uv run --project qa --locked python -m unittest discover -s tests -v
~~~

测试不得下载权重、依赖 CUDA、调用外部模型服务或执行真实模型。真实模型串行生成单独执行，音频样例用
tests/audio_cpp/generate_examples.py；输出放入运行数据目录。

## 架构与接口约束

- HTTP 入口负责校验、响应、存储和 worker 生命周期。阻塞锁、subprocess 和网络任务使用同步路由或线程池，
  不能阻塞异步事件循环。
- 所有 GPU provider 必须使用同一个 GPU_LOCK_FILE，保证跨进程串行执行，避免显存 OOM。纯 CPU/文件预检
  在获取锁前完成；推理结束后在 finally 中释放锁。队列默认等待 900 秒，部署值必须为正数，超时返回 503。
- `.quarantine` 标记存在时，任何 GPU provider 都不得推理。LocalAI 与 sd.cpp 按既有流程确认 backend 退出；
  仅使用 `scripts/localai/recover_quarantine.py` 完成确认后移除标记。
- 模型 API 健康检查不加载权重。音频上传按块暂存，默认单文件上限 64 MiB；不得整文件 read()、
  直接覆盖 sidecar 或将临时输入长期保存。
- MOSS-Image-SFT API 固定使用 text-to-image、官方 tokenizer 和 16 像素尺寸对齐，CFG 默认为 3；请求在共享 GPU 锁内生成单张 PNG，
  worker 未确认退出时必须保留 quarantine。
- FLUX.3 Klein API 使用 1024×1024、16 步、CFG 1.0、Euler 和 CPU offload 默认值；编辑路由接收 PNG/JPEG multipart 上传，
  默认上限 64 MiB，按块暂存到 `$RUNTIME_CACHE_DIR/sdcpp_uploads` 并在请求结束后删除；仅使用 `--ref-image` 时须由模型清单明确配置。
- audio.cpp 服务默认值、候选和 API 合同集中在候选 manifest 与 audio_cpp_runtime；修改服务合同后同步
  localai/manifests/capabilities.json 并运行能力清单校验。
- Qwen3-TTS Base 通过 WAV 参考音频克隆，且必须提供与音频逐字匹配的 `reference_text`；输入 `zh`/`zh-CN`
  会映射为 audio.cpp 接受的 `Chinese`。Confucius4 和 IndexTTS2.5 也通过 WAV 参考音频克隆；SeedVC 需要源音频和目标 WAV；
  Qwen3-ASR 返回转写 JSON；MiDashengLM-Gen 和 Stable Audio SFX 返回音频；VoxCPM2 允许无参考音频运行。
- BS-RoFormer、Mel-Band-RoFormer 与 HTDemucs 接收 WAV 上传，经一次 transform 请求的 `X-Audio-Stems`
  产物返回全部 WAV stems ZIP，不接受不完整或越界的 stem 清单；Qwen3-ForcedAligner 需要已知逐字稿，
  返回词级时间对齐 JSON，响应缺少 words 时间戳时返回上游合同错误，不把普通转写误报为对齐结果。
- Steam Audio 正式 balanced/immersive 路径必须保留对象边界，使用 Manifest v1 和重复 assets 字段，
  不在浏览器预混且不取 GPU 锁。Steam Audio pre-master 后只允许 loudnorm/编码，不叠加 Haas/aecho。
- diffuse、非 none 遮挡和几何反射尚未实现；不得将保留的语义字段描述为可用能力。

## 存储、清理和提交

- 上传经过 llm_local_runtime 流式暂存、校验、SHA-256 和原子提交。客户端 full_path 是逻辑标识，不能直接
  读取服务器任意路径。
- 默认目录：VoiceDesign storage/timbre/；控制面与服务临时文件位于 $RUNTIME_CACHE_DIR。FLUX 编辑上传临时目录为
  `$RUNTIME_CACHE_DIR/sdcpp_uploads`；新增 audio.cpp API 不长期保存上传或输出。
- 保留策略默认关闭；显式设置时先预览清理计划。不得删除用户上传、历史运行数据、生成结果或策略未覆盖目录。
- 训练代码不自动取得服务 GPU 锁；执行真实训练/预测需单独安排 GPU。
- 不提交权重、第三方源码、上传素材、生成音视频、训练数据、虚拟环境、缓存、密钥或机器专用绝对路径。
  Commit subject 使用简洁 Conventional Commit，例如 feat:、fix:、docs:。
- Python 注释和 Docstring 默认简体中文；标识符、类型名、库/API 名与通用技术术语保留英文。公共函数、公共类和
  重要业务入口提供 Google Style / PEP 257 Docstring。复杂并发、进程生命周期、GPU/CUDA 和兼容 workaround
  说明其原因；显然的赋值与简单条件不写逐行注释。
- 详细 Python 约定见 [docs/python-engineering.md](docs/python-engineering.md)。
