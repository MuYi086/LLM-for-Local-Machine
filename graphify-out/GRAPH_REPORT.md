# Graph Report - LLM-for-Local-Machine  (2026-12-12)

## Corpus Check
- 175 files · ~164,560 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 17 file(s) not represented in the graph (top: (none) 8, .lock 5, .sig 1)

## Summary
- 2165 nodes · 4494 edges · 145 communities (73 shown, 72 thin omitted)
- Extraction: 96% EXTRACTED · 4% INFERRED · 0% AMBIGUOUS · INFERRED: 198 edges (avg confidence: 0.87)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `d134401f`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- Value
- start.sh
- json
- audio_io.cpp
- time
- storage.py
- run_comparison.py
- build_audio_polisher_poc.py
- create_app
- validate_capabilities.py
- audio_cpp_runtime/service.py
- binaural_renderer.cpp
- Trace
- main
- LocalAIClient
- RenderSource
- design_qwen3-tts-1.7b-voicedesign/main.py
- subprocess
- os
- Trajectory
- SdcppConfig
- spatial_trajectory.py
- uuid
- .register_audio_cpp_candidates
- generate
- SpatialSource
- render_manifest.h
- check_service_inventory.py
- Flux3KleinImageApiTests
- generate_examples.py
- create_app
- CheckDocumentTest
- SteamAudioRenderProcessor
- run_single_model
- DaguJobTests
- main/main.py
- trajectory.cpp
- SpatialAudioExportError
- Vec3
- LocalAIManagerError
- experiments
- models.py
- RenderProgressRegistry
- AudioCppLocalAIClientTests
- recover_sdcpp
- main.cpp
- import_audio_polisher_to_easy_dataset.py
- speech
- qwen3_tts_voicedesign/generate_example.py
- quality.yml
- RenderOptions
- .start
- FakeLocalAIClient
- EaselBridgeTests
- card.yaml
- measured_results
- app.py
- localai_client.py
- inference_gateway/config.py
- NativeTrajectoryTests
- rules
- LocalAIManager
- _preflight_environment
- training_dimensions
- SdcppConfigTests
- ImageGenerationRequest
- moss.yaml
- voxcpm.yaml
- compare_audio_polisher_predictions.py
- SpeechRequest
- render_brief
- .__call__
- render_spatial_audio
- generate_examples
- create_app
- dagu/start.sh
- test_easel_bridge.py
- check_ports.py
- GpuRuntimeLockTests
- expected_metric_change
- recommended_path
- queues
- qwen3-tts-voicedesign-candidate.yaml
- specs.py
- llm-local-runtime
- failure_modes
- validation_status
- SpatialRenderRoute
- terminate_process_group
- run_service
- SoundGenerationRequest
- RenderStats
- receive
- interactions
- memory
- scale
- Handler
- SpatialRenderManifest
- build_parser
- BS-RoFormer-ep368-GGUF/generate_example.py
- gen_midashenglm/generate_example.py
- Mel-Band-RoFormer-GGUF/generate_example.py
- Qwen3-ForcedAligner-0.6B-GGUF/generate_example.py
- Stable-Audio-3-Medium-GGUF/generate_example.py
- ControlPlaneContractTests
- Flux3KleinImageDemoTests
- MossImageSftDemoTests
- StorageMaintenanceTests
- tts_confucius4-tts/generate_example.py
- tts_indextts2.5/generate_example.py
- tts_qwen3-1.7b-base/generate_example.py
- vc_seed-vc/generate_example.py
- _terminate_process_group
- VoiceDesignStartConfigTests
- find-polluter.sh
- build_steam_audio_renderer.sh script
- test_steam_audio_renderer_core.sh
- is_enabled

## God Nodes (most connected - your core abstractions)
1. `LocalAIManager` - 65 edges
2. `generate()` - 41 edges
3. `LocalAIManagerError` - 39 edges
4. `Value` - 35 edges
5. `run_single_model()` - 33 edges
6. `create_app()` - 28 edges
7. `Trajectory` - 27 edges
8. `GatewayConfig` - 25 edges
9. `WavReader` - 23 edges
10. `FloatWavMixer` - 23 edges

## Surprising Connections (you probably didn't know these)
- `LocalAIActiveScopeTests` --uses--> `GatewayConfig`  [INFERRED]
  tests/test_localai_active_scope.py → inference_gateway/src/inference_gateway/config.py
- `VoiceDesignCandidateTests` --uses--> `LocalAIManager`  [INFERRED]
  tests/qwen3_tts_voicedesign/test_localai_candidate.py → scripts/localai/manager.py
- `VoiceDesignCandidateTests` --uses--> `LocalAIManagerError`  [INFERRED]
  tests/qwen3_tts_voicedesign/test_localai_candidate.py → scripts/localai/manager.py
- `AudioCppCandidateRegistrationTests` --uses--> `LocalAIManager`  [INFERRED]
  tests/test_audio_cpp_candidate_registration.py → scripts/localai/manager.py
- `AudioCppCandidateRegistrationTests` --uses--> `LocalAIManagerError`  [INFERRED]
  tests/test_audio_cpp_candidate_registration.py → scripts/localai/manager.py

## Import Cycles
- None detected.

## Communities (145 total, 72 thin omitted)

### Community 0 - "Value"
Cohesion: 0.06
Nodes (29): ParseError, Value, storage_, ManifestError, parse(), Parser, position_, Value::as_array() (+21 more)

### Community 1 - "start.sh"
Cohesion: 0.03
Nodes (72): AUDIO_CPP_BS_ROFORMER_MODEL_FILE, AUDIO_CPP_CONFUCIUS4_TTS_MODEL_FILE, AUDIO_CPP_HTDEMUCS_MODEL_FILE, AUDIO_CPP_INDEX_TTS25_MODEL_FILE, AUDIO_CPP_MEL_BAND_ROFORMER_MODEL_FILE, AUDIO_CPP_MIDASHENGLM_GEN_MODEL_FILE, AUDIO_CPP_MOSS_SOUNDEFFECT_MODEL_FILE, AUDIO_CPP_QWEN3_ASR_MODEL_FILE (+64 more)

### Community 3 - "audio_io.cpp"
Cohesion: 0.05
Nodes (38): AudioData, channels, sample_rate, samples, AudioIoError, FloatWavMixer, channels_, file_ (+30 more)

### Community 4 - "time"
Cohesion: 0.07
Nodes (14): _stats(), _time(), enabled(), collect(), _number(), _query_gpu(), read_gpu(), read_memory() (+6 more)

### Community 5 - "storage.py"
Cohesion: 0.06
Nodes (18): _env_positive_float(), gpu_quarantine_path(), gpu_runtime_lock(), GpuLockTimeoutError, GpuQuarantinedError, GpuRuntimeMetrics, _read_gpu_memory_mib(), _VramSampler (+10 more)

### Community 6 - "run_comparison.py"
Cohesion: 0.08
Nodes (21): escape_html(), find_llama_server_pid(), format_memory_triplet(), format_metric(), inspect_page_quality(), main(), make_preview_copy(), parse_stream() (+13 more)

### Community 7 - "build_audio_polisher_poc.py"
Cohesion: 0.07
Nodes (27): build_dataset(), _choose_evenly(), clean_markdown(), _dataset_record(), _easy_dataset_record(), extract_candidate_chunks(), _is_narrative_candidate(), main() (+19 more)

### Community 8 - "create_app"
Cohesion: 0.09
Nodes (12): create_app(), clone_tts(), forced_alignment(), sound_generation(), tts_optional_reference(), AudioCppServiceTests, execute(), FakeLocalAIClient (+4 more)

### Community 9 - "validate_capabilities.py"
Cohesion: 0.09
Nodes (17): main(), _audio_cpp_candidate_for_service(), _audio_cpp_route_declarations(), _call_name(), CapabilityManifestError, CapabilityManifestSummary, _decorated_routes(), _fastapi_default_is_required() (+9 more)

### Community 10 - "audio_cpp_runtime/service.py"
Cohesion: 0.10
Nodes (19): GatewayConfig, _align_transcript(), _audio_response(), _convert_voice(), asr(), source_separation(), voice_conversion(), _generate_sound() (+11 more)

### Community 11 - "binaural_renderer.cpp"
Cohesion: 0.10
Nodes (14): RenderError, coordinates_for_source(), db_to_linear(), hrtf_tail_samples(), mix_center_source(), mix_point_source(), mix_preserved_source(), render_manifest() (+6 more)

### Community 12 - "Trace"
Cohesion: 0.09
Nodes (8): append_record(), numeric_fields(), TelemetryMiddleware, Trace, TelemetryTests, run(), run(), app()

### Community 13 - "main"
Cohesion: 0.10
Nodes (14): attach_result(), begin_test(), build_report(), resource_stats(), _directory(), _display(), end_test(), main() (+6 more)

### Community 14 - "LocalAIClient"
Cohesion: 0.10
Nodes (4): LocalAIRequestError, LocalAIClient, bounded_body(), set_remaining_timeout()

### Community 15 - "RenderSource"
Cohesion: 0.07
Nodes (27): RenderManifest, profile, sample_rate, sources, timeline_duration_ms, timeline_frames, version, RenderSource (+19 more)

### Community 16 - "design_qwen3-tts-1.7b-voicedesign/main.py"
Cohesion: 0.10
Nodes (11): _combine_wav_segments(), create_app(), design_voice(), _decode_wav(), _generate_segments(), generate(), InvalidAudioError, _load_gateway_config() (+3 more)

### Community 17 - "subprocess"
Cohesion: 0.12
Nodes (10): cuda_status(), execute(), _json_bytes(), main(), _publish(), _sync_directory(), _validate_media(), main() (+2 more)

### Community 18 - "os"
Cohesion: 0.10
Nodes (9): _validate_output(), write_marker(), main(), expand_path(), main(), parse_args(), _environment_lock_path(), _sync_marker_directory() (+1 more)

### Community 19 - "Trajectory"
Cohesion: 0.09
Nodes (23): Trajectory, azimuth_degrees, duration_seconds, elevation_degrees, end, end_angle_degrees, end_distance_m, height_m (+15 more)

### Community 20 - "SdcppConfig"
Cohesion: 0.10
Nodes (8): local_path(), SdcppConfig, _load_runtime(), create_app(), _load_runtime(), run_service(), main(), SdcppCliTests

### Community 21 - "spatial_trajectory.py"
Cohesion: 0.12
Nodes (10): CircularTrajectory, LinearTrajectory, MotionTrajectory, RadialTrajectory, StaticTrajectory, TrajectoryModel, validate_position(), validate_segment() (+2 more)

### Community 22 - "uuid"
Cohesion: 0.13
Nodes (10): _decode_png(), _default_output(), generate_and_edit_example(), main(), _multipart_body(), _save_exclusive(), _default_output(), generate_example() (+2 more)

### Community 24 - "generate"
Cohesion: 0.18
Nodes (3): generate(), GenerationCancelledError, SdcppExecutionTests

### Community 25 - "SpatialSource"
Cohesion: 0.09
Nodes (5): SpatialManifestError, SpatialPlan, SpatialScene, SpatialSource, StrictModel

### Community 27 - "check_service_inventory.py"
Cohesion: 0.13
Nodes (11): build_expected_inventory(), _check_count_claims(), check_document(), _check_port_table(), check_start_sh(), cn_to_int(), ExpectedInventory, int_to_cn() (+3 more)

### Community 28 - "Flux3KleinImageApiTests"
Cohesion: 0.09
Nodes (3): GenerationResult, Flux3KleinImageApiTests, MossImageSftApiTests

### Community 29 - "generate_examples.py"
Cohesion: 0.17
Nodes (8): _generate_one(), _has_valid_word_timestamps(), _multipart_body(), _post(), _save_wav(), _save_zip(), _validate_wav(), _write_json()

### Community 30 - "create_app"
Cohesion: 0.11
Nodes (9): create_app(), edit_image(), execute(), generate_image(), ImageData, ImageGenerationRequest, ImageGenerationResponse, run_service() (+1 more)

### Community 31 - "CheckDocumentTest"
Cohesion: 0.10
Nodes (5): BuildInventoryTest, CheckDocumentTest, ChineseNumeralTest, _load_module(), RepositoryConsistencyTest

### Community 33 - "run_single_model"
Cohesion: 0.11
Nodes (6): main(), run_single_model(), main(), main(), main(), main()

### Community 35 - "main/main.py"
Cohesion: 0.10
Nodes (5): expand_path(), ForceCORS, get_spatial_render_progress(), health(), spatial_export_available()

### Community 36 - "trajectory.cpp"
Cohesion: 0.23
Nodes (14): TrajectoryError, allowed(), ease(), interpolate(), load_trajectory(), number(), optional_choice(), optional_number() (+6 more)

### Community 37 - "SpatialAudioExportError"
Cohesion: 0.13
Nodes (5): AudioMasteringProcessor, build_pre_master_filter(), SpatialAudioExportError, SpatialAudioExportResult, SpatialAudioProcessor

### Community 38 - "Vec3"
Cohesion: 0.19
Nodes (15): SpatialCoordinates, end, start, Vec3, x, y, z, blend_for_label() (+7 more)

### Community 40 - "experiments"
Cohesion: 0.12
Nodes (17): baseline_peak_mem_gb, dp, model, name, note, parallelism, peak_mem_gb, pp (+9 more)

### Community 41 - "models.py"
Cohesion: 0.19
Nodes (6): positive_number(), _fields(), GenerationRequest, _integer(), load_models(), ModelSpec

### Community 44 - "AudioCppLocalAIClientTests"
Cohesion: 0.18
Nodes (3): AudioCppLocalAIClientTests, capture_request(), _gateway_config()

### Community 45 - "recover_sdcpp"
Cohesion: 0.18
Nodes (7): clear_marker(), group_active(), process_identity(), recover_sdcpp(), stop_process_group(), sync_directory(), verify_identity_before_cleanup()

### Community 46 - "main.cpp"
Cohesion: 0.28
Nodes (9): ArgumentError, main(), parse_arguments(), parse_distance_exponent(), parse_positive_integer(), parse_vector(), print_report(), require_argument() (+1 more)

### Community 47 - "import_audio_polisher_to_easy_dataset.py"
Cohesion: 0.18
Nodes (5): decide_dataset_import(), EasyDatasetClient, import_project(), main(), parse_args()

### Community 48 - "speech"
Cohesion: 0.17
Nodes (9): image_generation(), post_json(), speech(), _error(), _is_wav(), _read_limited(), _upstream_headers(), upstream() (+1 more)

### Community 49 - "qwen3_tts_voicedesign/generate_example.py"
Cohesion: 0.18
Nodes (5): build_parser(), generate_example(), main(), _stored_response_path(), validate_wav()

### Community 50 - "quality.yml"
Cohesion: 0.13
Nodes (13): jobs, qa, name, on, pull_request, push, runs-on, steps (+5 more)

### Community 51 - "RenderOptions"
Cohesion: 0.13
Nodes (12): RenderOptions, assets_dir, distance_exponent, force_bilinear, frame_size, hrtf_path, output_path, preserve_tail (+4 more)

### Community 53 - "FakeLocalAIClient"
Cohesion: 0.20
Nodes (3): FakeLocalAIClient, make_wav(), VoiceDesignServiceTests

### Community 55 - "card.yaml"
Cohesion: 0.14
Nodes (13): avoid_when, config_keys, enable_when, evidence, feature_meaning, PYTORCH_CUDA_ALLOC_CONF, sequence_parallel_input_regather, follow_up_validation (+5 more)

### Community 56 - "measured_results"
Cohesion: 0.14
Nodes (14): measured_results, dataset, gbs, golden_tflops, gpu, gpus, mbs, model (+6 more)

### Community 57 - "app.py"
Cohesion: 0.19
Nodes (6): BridgeSettings, _positive_float(), _positive_int(), _settings_from_environment(), _transcode_wav_to_mp3(), _validate_upstream_url()

### Community 58 - "localai_client.py"
Cohesion: 0.23
Nodes (5): BackendQuarantinedError, GatewayError, LocalAIUnavailableError, UnsupportedCapabilityError, execute_localai_operation()

### Community 59 - "inference_gateway/config.py"
Cohesion: 0.24
Nodes (6): _is_loopback(), load_gateway_config(), _nonnegative_float(), _positive_float(), _validate_base_url(), GatewayConfigurationError

### Community 61 - "rules"
Cohesion: 0.14
Nodes (13): guidance, guidance, context, operations, apply, archive, rules, design (+5 more)

### Community 62 - "LocalAIManager"
Cohesion: 0.20
Nodes (3): LocalAIManager, main(), main()

### Community 63 - "_preflight_environment"
Cohesion: 0.23
Nodes (3): _preflight_environment(), StartServicesTests, _write_fake_python()

### Community 64 - "training_dimensions"
Cohesion: 0.15
Nodes (13): confidence, effect, rationale, confidence, effect, rationale, confidence, effect (+5 more)

### Community 66 - "ImageGenerationRequest"
Cohesion: 0.18
Nodes (5): generate_image(), _dimensions(), ImageData, ImageGenerationRequest, ImageGenerationResponse

### Community 67 - "moss.yaml"
Cohesion: 0.17
Nodes (11): params, name, required, queue, steps, action, id, with (+3 more)

### Community 68 - "voxcpm.yaml"
Cohesion: 0.17
Nodes (11): params, name, required, queue, steps, action, id, with (+3 more)

### Community 69 - "compare_audio_polisher_predictions.py"
Cohesion: 0.26
Nodes (5): compare_predictions(), main(), parse_args(), _read_predictions(), _summarize()

### Community 72 - "render_brief"
Cohesion: 0.24
Nodes (4): render_brief(), number(), peak(), TelemetryBriefTests

### Community 75 - "render_spatial_audio"
Cohesion: 0.22
Nodes (5): export_audio(), render_spatial_audio(), fail_response(), report_progress(), RenderProgressError

### Community 76 - "generate_examples"
Cohesion: 0.33
Nodes (4): _execute(), generate_examples(), _model_candidates(), AudioCppModelTestDirectoryTests

### Community 78 - "dagu/start.sh"
Cohesion: 0.25
Nodes (7): DAGU_AUTH_MODE, DAGU_DAGS_DIR, DAGU_HOME, DAGU_HOST, DAGU_JOB_ROOT, DAGU_PORT, start.sh script

### Community 82 - "expected_metric_change"
Cohesion: 0.33
Nodes (6): expected_metric_change, conditions, direction, evidence, magnitude, metric

### Community 83 - "recommended_path"
Cohesion: 0.33
Nodes (6): recommended_path, first_try, fourth, last_resort, second, third

### Community 84 - "queues"
Cohesion: 0.33
Nodes (5): max_concurrency, name, queues, config, enabled

### Community 85 - "qwen3-tts-voicedesign-candidate.yaml"
Cohesion: 0.33
Nodes (5): backend, name, options, parameters, model

### Community 87 - "llm-local-runtime"
Cohesion: 0.53
Nodes (6): audio-cpp-runtime, llm-local-backend-no-model-qa, llm-local-control-plane, llm-local-inference-gateway, llm-local-runtime, qwen3-tts-voicedesign-service

### Community 88 - "failure_modes"
Cohesion: 0.40
Nodes (5): failure_modes, fix, likely_cause, name, symptom

### Community 89 - "validation_status"
Cohesion: 0.40
Nodes (5): validation_status, cpu_offloading_pp_incompatibility, expandable_segments, llama3_70b_sft_fp8_cs_experiment, lora_sequence_parallel_input_regather

### Community 95 - "RenderStats"
Cohesion: 0.40
Nodes (4): RenderStats, direct_settle_samples, output_frames, tail_samples

### Community 98 - "interactions"
Cohesion: 0.50
Nodes (4): interactions, conditional, incompatible, required

### Community 99 - "memory"
Cohesion: 0.50
Nodes (4): confidence, effect, rationale, memory

### Community 100 - "scale"
Cohesion: 0.50
Nodes (4): confidence, effect, rationale, scale

## Knowledge Gaps
- **158 isolated node(s):** `storage_`, `position_`, `AUDIO_CPP_BS_ROFORMER_MODEL_FILE`, `AUDIO_CPP_CONFUCIUS4_TTS_MODEL_FILE`, `AUDIO_CPP_HTDEMUCS_MODEL_FILE` (+153 more)
  These have ≤1 connection - possible missing edges. (Counts symbols only; 1000 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **72 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `LocalAIManager` connect `LocalAIManager` to `json`, `LocalAIManagerError`, `._terminate_process_group`, `Path`, `._ensure_install_stamp`, `os`, `.start`, `.register_audio_cpp_candidates`?**
  _High betweenness centrality (0.047) - this node is a cross-community bridge._
- **Are the 3 inferred relationships involving `LocalAIManager` (e.g. with `VoiceDesignCandidateTests` and `AudioCppCandidateRegistrationTests`) actually correct?**
  _`LocalAIManager` has 3 INFERRED edges - model-reasoned connections that need verification._
- **What connects `storage_`, `position_`, `AUDIO_CPP_BS_ROFORMER_MODEL_FILE` to the rest of the system?**
  _158 weakly-connected nodes found - possible missing edges._
- **Should `Value` be split into smaller, more focused modules?**
  _Cohesion score 0.06385964912280702 - nodes in this community are weakly interconnected._
- **Why does `DaguJobTests` connect `DaguJobTests` to `subprocess`?**
  _High betweenness centrality (0.025) - this node is a cross-community bridge._
- **Should `start.sh` be split into smaller, more focused modules?**
  _Cohesion score 0.02702702702702703 - nodes in this community are weakly interconnected._
- **Why does `WavReader` connect `audio_io.cpp` to `render_manifest.h`, `binaural_renderer.cpp`?**
  _High betweenness centrality (0.024) - this node is a cross-community bridge._