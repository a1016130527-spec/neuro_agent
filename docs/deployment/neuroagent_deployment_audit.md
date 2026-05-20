# NeuroAgent Deployment Audit

## 1. Executive Summary

This audit reviews the current NeuroAgent repository as a deployable web service for paper review, collaborators, and external researchers. The repository already contains a FastAPI web entry point, a static HTML frontend, a toolbox-driven execution layer, benchmark runners, and local vLLM/Qwen serving scripts. It is not yet production-ready as a public multi-user service.

Main conclusion: the current codebase is best suited for an **审稿人专用受控 demo** or a **single-user/small-group web demo**, not a public open upload service. The recommended paper-review deployment is a single VM or institutional server running Docker Compose with FastAPI, a local or remote OpenAI-compatible LLM endpoint, preloaded demo data, strict upload limits, authentication, and one background worker queue. GPU is only required if Qwen is served locally; it is not required if Qwen is accessed through an API endpoint.

Current risk level for public deployment is high because `/analyze` executes long-running neuroimaging work synchronously through SSE, uploads are placed in shared `temp_data`, CORS is open, there is no authentication, no per-user task isolation, no file-size enforcement, no explicit execution timeout, and outputs may include local absolute paths in provenance and benchmark artifacts.

Recommended reviewer setup: deploy a controlled demo with token-protected access, small file upload only, preloaded BAT/autism and benchmark examples, one worker, local disk retention for 7-14 days, no anonymous public traffic, and either a local Qwen/vLLM endpoint on a GPU machine or a private API-compatible LLM endpoint.

## 2. Current Repository Entry Points

Primary web service entry point:

- `main.py`: creates `FastAPI()`, mounts `/static` and `/temp_data`, includes `app.api.routes.router`, and runs `uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)`.
- `app/api/routes.py`: defines the main web/API routes, especially `POST /analyze`, `GET /preview/{filename}`, `GET /report/{filename}`, `GET /atlas/aal/*`, `GET /roi_mask`, `GET /mni_template`, `GET /genes`, and `GET /`.
- `static/index.html`: frontend entry point mounted by `main.py`.

Core agent and toolbox entry points:

- `app/agents/planner.py`: `planner_agent()` and `get_plan_json()`. It selects local templates for common tasks and falls back to an OpenAI-compatible chat completion endpoint.
- `app/agents/executer.py`: `executer_agent()`. It streams step logs, resolves plan arguments, calls toolbox functions dynamically by action name, and appends evaluator output.
- `app/agents/evaluator.py`: `evaluator_agent()`. It reviews `toolbox.trace_log` and adds structured insights/warnings.
- `app/core/toolbox.py`: `NeuroToolbox` and the module-level `toolbox` instance. Important callable actions include `inspect_data`, `preprocess_standardize_space`, `parcellate_and_extract`, `auto_annotate_static_map`, `calculate_lateralization`, `generate_report`, `region_functional_enrichment`, `region_gene_enrichment`, `gene_expression_decoding`, `gene_expression_map`, `receptor_gene_colocalization`, and matrix/network helpers.

Benchmark and case runner entry points:

- `benchmarks/run/run_neuroagent.py`: main benchmark runner for NeuroAgent. It can use `get_plan_json()` when `NEUROAGENT_BENCH_USE_PLANNER=1` and the planner backend is reachable; otherwise it builds explicit benchmark plans.
- `benchmarks/run/run_batch.py`: batch execution driver.
- `benchmarks/run/run_atlas_task_multi_baseline_compare.py`: multi-baseline annotation/lateralization comparison driver.
- `benchmarks/run/atlas_task_baselines.py`: nilearn/ANTsPy/AFNI/FSL-like baseline logic.
- `benchmarks/run/run_network_report_neuroagent.py` and `benchmarks/run/run_recovery_neuroagent.py`: task-specific NeuroAgent benchmark runners.
- `scripts/run_bat_autism_case_study.py`: reproducible paper case runner for `BAT_V1.1/test_image/autisim_cluster.nii`.
- `run_annotation_v3_full_serial.sh`, `run_annotation_v3_one_method.sh`, and `run_semantic_v2_20260425.sh`: historical benchmark orchestration scripts.

Current deployment fit:

- `a. 只读 demo`: suitable if restricted to preloaded sample data and result browsing.
- `b. 单用户 Web app`: suitable with current architecture after adding authentication and upload limits.
- `c. 多用户任务队列式服务`: not suitable without architectural changes; needs queue, worker isolation, job IDs, storage separation, and quotas.
- `d. API service`: partially suitable; `POST /analyze` is SSE-centric and synchronous, so production API should add async job submission/status/result endpoints.
- `e. 审稿人专用受控 demo`: best current fit.

## 3. Runtime Dependencies

Python dependency files:

- `requirements.txt`: FastAPI, uvicorn, python-multipart, pydantic, openai, requests, pyyaml, numpy, scipy, pandas, nibabel, nilearn, bctpy, torch, transformers, peft, datasets, bitsandbytes, vllm, modelscope, neuromaps.
- `requirements-dev.txt`: pytest, pytest-asyncio, pytest-cov, httpx, ruff, and core API/neuroimaging packages for tests.

Python version:

- No `pyproject.toml`, `setup.py`, or explicit `python_requires` was found. Local command output reports `Python 3.13.9`, but this should be treated as environment-specific rather than a declared compatibility target.
- Practical deployment recommendation: Python 3.10 or 3.11 for vLLM, torch, nilearn, nibabel, scipy, and neuromaps compatibility. Python 3.13 may be risky for binary package availability.

Neuroimaging/scientific dependencies:

- Required by the app path: `nibabel`, `nilearn`, `numpy`, `scipy`, `pandas`, `bctpy`.
- Used for optional/local data: BAT `.mat` files via scipy, atlas fetch/cache via nilearn, CIFTI/GIfTI handling via nibabel.
- Optional benchmark/system backends: ANTs (`antsRegistration`, `antsApplyTransforms`), Connectome Workbench (`wb_command`), AFNI (`3dROIstats`), FSL (`fslstats`), ANTsPy (`ants.label_stats`), FreeSurfer ROI backend in `benchmarks/runtime/lib/freesurfer_roi_backend.py`.
- `networkx` was requested for checking; it is not listed in `requirements.txt` and was not identified as a core dependency in the scanned app paths. Status: unknown/not required by current main app path.

External binary dependencies:

- ANTs: `app/core/toolbox.py` uses `antsRegistration` and `antsApplyTransforms` for non-MNI volumetric registration in `preprocess_standardize_space` and `_register_to_mni_ants`.
- Connectome Workbench: `app/config.py` defines `WB_COMMAND`; `app/core/toolbox.py` uses it for CIFTI/GIfTI projection to volume. `scripts/validate_cifti_planner.py` explicitly checks `wb_command`.
- AFNI: benchmark backend uses `3dROIstats` in `benchmarks/runtime/lib/afni_3droistats_roi_backend.py`.
- FSL: benchmark baseline searches for `fslstats` in `benchmarks/run/atlas_task_baselines.py`; current code includes Python fallback when absent.
- FreeSurfer: benchmark runtime has a FreeSurfer ROI backend, but it is not part of the main FastAPI app path.

Docker suitability:

- The Python API and nilearn/nibabel toolbox are Docker-friendly.
- ANTs and Connectome Workbench can be Dockerized but increase image size and build complexity.
- FSL and FreeSurfer have licensing/redistribution considerations and should not be bundled into a public container without checking license terms. FSL is easier to avoid because current benchmark code has a fallback; FreeSurfer should remain optional.
- vLLM/Qwen local inference is Docker-friendly only with NVIDIA Container Toolkit and pinned CUDA/torch/vLLM versions.

External assets:

- `scripts/bootstrap_external_assets.sh` creates symlinks for `model_weights`, `data`, `temp_data`, `BAT_V1.1`, `.venv`, `unsloth_env`, and CIFTI test data.
- Current linked asset sizes observed locally: `model_weights` about 9.4G, `benchmarks/data` about 3.6G, `BAT_V1.1` about 731M, `data` about 533M, `temp_data` about 236M. These are current workspace observations, not declared minimums.

## 4. LLM and Qwen Usage

Current LLM mode: **hybrid, but the deployable app path uses an OpenAI-compatible API endpoint.**

Evidence:

- `app/config.py` creates `AsyncOpenAI(api_key="EMPTY", base_url="http://localhost:8001/v1")`.
- `BASE_MODEL_NAME`, `PLANNER_MODEL_NAME`, and `MODEL_NAME` are set to `Qwen3-30B-A3B-Instruct-2507-Planner`.
- `app/agents/planner.py` calls `client.chat.completions.create(...)` in `_fix_json_with_llm`, `_step1_nl_steps`, `_step2_infer_tools`, and fallback streaming planner mode.
- `vllm_planner_8001_single_gpu1.sh`, `vllm-qw30b.sh`, `vllm-qw30b-planner.sh`, and `vllm_qw30b_merge1.sh` start vLLM on port 8001 with Qwen model paths.
- `train_planner_lora.py`, `test_planner_lora.py`, and `model_merge_lora.py` support local LoRA training/testing/merging and are not needed for normal web inference.

Default model/config details:

- Base URL: `http://localhost:8001/v1` in `app/config.py`.
- API key: `EMPTY` in `app/config.py`.
- Default served model: `Qwen3-30B-A3B-Instruct-2507-Planner`.
- Context config: `MODEL_CONFIG` sets `max_context=4096`, `default_max_output=1024`.
- Planner fallback streaming call uses `temperature=0.0`, `stream=True`, `response_format={"type": "json_object"}`, and computed `max_tokens`.
- JSON repair call uses `temperature=0`, `max_tokens=4096`.
- Step inference calls use `max_tokens=1024` and `512`.
- Timeout/retry: no general LLM timeout or retry policy was found in `app/agents/planner.py`. `benchmarks/run/run_neuroagent.py` wraps planner use in `asyncio.wait_for(..., timeout=30)` only for benchmark planner mode.

GPU requirement:

- If Qwen is called through an API-compatible endpoint on another machine or managed provider, the NeuroAgent web/API server does not need a GPU.
- If Qwen is served locally with vLLM, a GPU server is required.

Local Qwen GPU estimates, marked estimated:

| Model class | Practical deployment estimate |
| --- | --- |
| Qwen 7B | estimated 12-16 GB VRAM for FP16/BF16, 8-12 GB with 4-bit/8-bit quantization depending on context and batching |
| Qwen 14B | estimated 24-32 GB VRAM FP16/BF16, 16-24 GB with quantization |
| Qwen 30B/32B | estimated 48-80 GB VRAM FP16/BF16, 24-48 GB with 4-bit/8-bit quantization; current scripts use bitsandbytes/FP8/offload and `max-num-seqs 1` |
| Qwen 72B | estimated 160 GB+ VRAM FP16/BF16, 48-96 GB+ with aggressive quantization/tensor parallelism; multi-GPU strongly recommended |

The repository's active local inference scripts target a Qwen3 30B-class model and include single-GPU quantized and two-GPU configurations. For paper review, local 30B inference is feasible but operationally heavier than an API endpoint.

## 5. Compute and Storage Requirements

Observed benchmark timing data is partial. Some `benchmarks/runs/*/summary.json` files include elapsed seconds, but many annotation/lateralization summaries only record counts. The following estimates combine observed run summaries, code structure, and typical 3D neuroimaging workload sizes.

Typical per-task estimates:

| Task | CPU | Memory | Disk | Time |
| --- | --- | --- | --- | --- |
| input inspection only | 1 CPU core | estimated 0.2-1 GB | none beyond input | estimated <1-5 s for normal NIfTI/CIFTI |
| ROI extraction with atlas | 1-4 CPU cores | estimated 1-4 GB for 3D maps; higher for 4D/multimap | JSON output KB-MB; temp resampling may create tens to hundreds of MB | estimated 5-60 s for 3D NIfTI; more for large 4D |
| annotation | 1-4 CPU cores | estimated 1-4 GB | JSON output KB-MB | estimated 5-90 s depending on atlas, resampling, and top-k |
| lateralization | 1 CPU core | estimated <1 GB after ROI JSON exists | JSON output KB | estimated <1-5 s |
| network/report generation | 1 CPU core | estimated <1-2 GB unless matrix is large | HTML report plus provenance KB-MB | estimated 1-10 s |
| full end-to-end case | 2-8 CPU cores recommended | estimated 4-16 GB; 16-32 GB if ANTs registration or large maps | tens to hundreds of MB per task with intermediates | estimated 1-5 min for MNI-like/resample workflows; 10-60+ min if full ANTs SyN registration runs |
| batch benchmark run | CPU-bound; 4-32 cores useful | estimated 8-64 GB depending on parallelism | several GB to tens of GB for run artifacts | observed examples: `roi_grid_policy_full_100_20260424` 857.952 s for 100 cases; `roi_30_compare_20260424` 408.346 s for 30 cases; `roi_nilearn_mean_10_20260424` 144.891 s for 10 cases |

Storage requirements:

- Minimal reviewer demo: estimated 30-80 GB disk if including app, Docker images, BAT resources, selected benchmark examples, temporary outputs, and logs.
- Full local benchmark and model setup observed in this workspace already exceeds 15 GB excluding Docker image layers and environments.
- Public service: start at 200-500 GB object/block storage if uploads and reports are retained; scale by retention policy and average input/output size.
- Local Qwen inference: add model storage. Current observed `model_weights` is about 9.4G, but full model variants can be much larger depending on precision and whether base, LoRA, merged, and cache copies are retained.

## 6. Recommended Deployment Architectures

Current synchronous web execution:

- `POST /analyze` in `app/api/routes.py` saves an uploaded file to shared `temp_data`, runs `toolbox.inspect_data`, calls `planner_agent`, and then streams `executer_agent` results through `StreamingResponse`.
- This is acceptable for a single active user or a controlled demo.
- It is not appropriate for public synchronous API execution because ANTs registration, atlas resampling, CIFTI conversion, gene decoding, and LLM calls can occupy worker processes for long periods.

Recommended target architecture:

`Frontend -> Backend API -> Queue -> Worker -> Storage -> Result viewer`

Components:

- Frontend: keep current static UI or replace with a simple React/Vue/HTML frontend.
- Backend API: FastAPI is recommended because the repository already uses it.
- Queue: Celery + Redis for a straightforward Python deployment, or RQ/Arq for simpler async queues. Celery is better if retries, time limits, and worker pools are needed.
- Database: PostgreSQL for users, job metadata, status, audit logs, quotas, and result metadata.
- Storage: local disk for reviewer demo; MinIO/S3-compatible object storage for public service.
- Reverse proxy: Nginx or Caddy for HTTPS, upload limits, request buffering policy, auth proxy, and static file delivery.
- Result viewer: serve signed URLs or token-protected API routes; do not mount all `temp_data` publicly.

Minimum viable reviewer architecture:

- Single VM.
- Docker Compose services: `nginx`, `api` (FastAPI), `redis`, `worker`, optional `vllm`.
- One queue worker with concurrency 1-2.
- Token-protected reviewer access.
- Preloaded examples and restricted upload path.
- Local disk with scheduled cleanup.
- If using remote Qwen API: CPU-only VM is enough.
- If using local Qwen: one GPU VM or separate GPU inference host.

Formal public academic service architecture:

- Nginx/Caddy with HTTPS and upload limits.
- FastAPI backend with job submission/status/result endpoints.
- Celery workers split by queue: `light` for inspection/report/LI, `heavy` for registration/CIFTI/gene decoding, `llm` for planner.
- Redis as broker; PostgreSQL as durable job database.
- MinIO/S3 for uploads/results.
- Separate vLLM inference service or managed LLM API.
- Centralized logs and metrics; per-job structured provenance.

Scaling assumptions:

- 5 simultaneous tasks: one 8-16 vCPU, 32-64 GB RAM server can work if only 1-2 heavy workers run concurrently. GPU only if local Qwen.
- 20 simultaneous tasks: separate API and worker nodes; 3-5 workers for light tasks, 1-2 heavy registration workers, object storage, PostgreSQL, Redis. Local Qwen should be a separate GPU service.
- 50 simultaneous tasks: Kubernetes or managed container service; autoscaled CPU workers; strict queue classes; object storage; CDN for static/report downloads; dedicated multi-GPU LLM service or external API.

## 7. Security and Data Governance Checklist

Current file handling findings:

- `app/api/routes.py` uses `os.path.basename(file.filename)` before saving uploads, which reduces path traversal risk on upload names.
- Uploads are saved into shared `temp_data` with the original basename. This can cause filename collisions and cross-user visibility.
- `main.py` mounts `/temp_data` as public static files. This exposes generated outputs and potentially uploaded files if their names are known.
- `app/api/routes.py` has `_safe_under_temp()` for preview/report reads and rejects path escape; tests cover report path escape in `tests/api/test_route_security.py`.
- `app/core/utils.py` has `SEARCH_DIRS = ["temp_data", "uploads", "data", "."]` and `smart_resolve_path()`, which can resolve arbitrary plan-provided file names from broad local directories. In a public service this expands file-read risk if planner/user input can influence paths.
- `app/core/toolbox.py` writes outputs to caller-provided `output_path` values in many functions without a shared per-job path policy.
- `generate_report()` records `input_path`, `input_sha256`, git commit, platform, CPU, GPU, and package versions; this is useful for provenance but should be sanitized before public download.
- No authentication, authorization, upload quota, file-size limit, per-user job quota, malware scanning, DICOM/PHI detection, retention policy, or global timeout was found in the main app path.
- CORS is `allow_origins=["*"]` in `main.py`.

Security restrictions required before external use:

- Authentication: reviewer token or institutional login; no anonymous public upload for paper-review demo.
- File-size limit: enforce at Nginx and application level. Suggested reviewer limit: 50-100 MB per file; public service limits should be quota-based.
- File type whitelist: allow `.nii`, `.nii.gz`, `.dscalar.nii`, `.dtseries.nii`, `.func.gii`, `.shape.gii`, `.gii`, `.csv`, `.txt`, `.npy`, `.mat` only when the specific task needs them.
- Content validation: verify with nibabel/scipy/pandas before queueing; reject archives and unexpected binary payloads.
- Per-job directories: save uploads and outputs under `storage/jobs/{job_id}/...`; never use shared basenames.
- Disable public `/temp_data` mount; replace with authenticated or signed result routes.
- Path sandbox: toolbox should accept only job-local input paths and approved read-only atlas/resource paths.
- Queue timeouts: inspection 30 s, ROI/annotation 5-10 min, ANTs registration 30-60 min, full job maximum set by service tier.
- Worker sandbox: run workers as non-root, no write access outside job storage, read-only resource mounts, CPU/memory limits.
- Per-user quotas: concurrent jobs, daily jobs, total storage, and total CPU time.
- Temporary cleanup: delete raw uploads and intermediates after 7-14 days for reviewer demo; user-configurable retention for public service.
- Output sanitization: avoid exposing absolute local paths, home directories, GPU IDs, full platform string, or original PHI-containing filenames in public reports.
- Logging: avoid recording original patient identifiers, uploaded local filenames, absolute client paths, or raw user prompts if they may contain sensitive data.
- Network egress: block arbitrary outbound network from workers except approved LLM endpoint and approved atlas/resource fetches.
- Reviewer demo: protect with a shared token or per-reviewer token, HTTPS, rate limits, and a kill switch.

## 8. China Mainland / Overseas Accessibility Considerations

Mainland China hosting for overseas reviewers:

- Possible issues: cross-border latency, unstable access from overseas networks, slow file downloads, DNS/CDN variability, institutional firewall behavior, and potential unavailability of external LLM APIs depending on provider/network route.
- If using a public domain on a mainland server, ICP filing/备案 and institutional network approval may be required. This is not legal advice; consult the university/institution and cloud provider.
- GitHub/raw asset downloads are unreliable enough that `main.py` monkey-patches `requests.get` for `raw.githubusercontent.com` through a mirror. For deployment, assets should be pre-bundled or mounted; do not rely on runtime GitHub downloads.

Hong Kong/Singapore/Japan/US hosting for China users:

- Possible issues: domestic users may see higher latency, slower upload/download of large NIfTI files, intermittent access to overseas domains, and LLM API availability differences.
- If Qwen/vLLM is local on the same overseas VM, LLM availability is under your control but GPU cost increases.
- If Qwen is accessed through a mainland API from an overseas server, cross-border API latency and stability become a dependency.

Recommended placement:

- Paper submission / Nature sub-journal reviewer demo: Hong Kong, Singapore, Japan, or a US academic/cloud region is technically preferable for international reviewer access. Use HTTPS, no备案 dependency, preloaded sample data, and small upload limits.
- Formal open service: use two deployments or global object storage/CDN if both domestic and international users matter. A practical model is an international primary demo plus an institutional/mainland mirror for domestic collaboration, with identical container images and preloaded resources.

Compliance topics to consult:

- Whether external upload of brain maps is allowed by the institution.
- Whether uploaded files may contain patient-derived or human subject data.
- Data retention and deletion requirements.
- Cross-border data transfer policy.
- Domain/HTTPS/ICP filing requirements if hosted in mainland China.
- LLM API terms, model output logging, and whether uploaded data can be sent to third-party APIs.
- Licenses for FSL, FreeSurfer, atlas resources, BAT resources, Qwen model weights, and any pretrained LoRA/merged model.

## 9. Cost Estimation Parameters

Do not estimate cloud price until these parameters are specified:

| Parameter | Why it matters |
| --- | --- |
| Monthly active users | Determines API, storage, queue, and support scale |
| Tasks per user per month | Converts users into monthly job count |
| Average input file size | Drives upload bandwidth, storage, and processing memory |
| Maximum input file size | Determines Nginx/API limits and worst-case disk/RAM |
| File types allowed | CIFTI/GIfTI/4D NIfTI can be more expensive than small 3D NIfTI |
| Single-task CPU time | Drives worker count and compute cost |
| Single-task memory peak | Determines VM/container size |
| Percentage requiring ANTs registration | Heavy driver of CPU time and queue duration |
| Percentage requiring CIFTI/GIfTI conversion | Requires Connectome Workbench and surface resources |
| Whether Qwen API is used | Determines token cost and removes GPU server cost |
| LLM input/output tokens per task | Required for API billing estimate |
| Whether local GPU inference is required | Determines GPU VM and model-serving cost |
| Target LLM model size | 7B/14B/30B/72B changes GPU needs sharply |
| Desired concurrent jobs | Determines number of workers and queue sizing |
| Result retention duration | Drives object/block storage cost |
| Whether raw uploads are retained | Major data governance and storage factor |
| Whether anonymous upload is allowed | Drives abuse prevention and overprovisioning |
| HTTPS/domain/CDN requirements | Adds domain, certificate/proxy/CDN considerations |
| Object storage required | Determines MinIO/S3 cost and backup strategy |
| Database retention/audit policy | Determines PostgreSQL storage and backup needs |
| Backup/disaster recovery requirement | Determines snapshot and cross-region storage |
| China mainland备案/CDN need | Adds compliance and infrastructure cost |

## 10. Actionable Next Steps

1. Freeze a reviewer-demo branch or tag and pin dependencies with a lock file or Docker image.
2. Add a production configuration layer: `NEUROAGENT_STORAGE_ROOT`, `NEUROAGENT_LLM_BASE_URL`, `NEUROAGENT_LLM_API_KEY`, `NEUROAGENT_MODEL_NAME`, upload size limits, and retention settings.
3. Replace direct synchronous `/analyze` execution with job submission/status/result endpoints backed by Redis/Celery, while preserving SSE as a job-progress stream.
4. Move every upload/output into a per-job directory and remove the public `/temp_data` static mount.
5. Add reviewer-token authentication, HTTPS, CORS allowlist, rate limits, and Nginx request size limits.
6. Pre-bundle or mount required atlases, BAT resources, Schaefer labels, AAL fallback, MNI template/cache, and optional fsLR32k surfaces. Avoid runtime downloads for demo reliability.
7. Decide LLM mode: remote OpenAI-compatible Qwen endpoint for simplest demo, or local vLLM 30B if data/API independence is required.
8. Add operational tests: one demo NIfTI, one CIFTI/GIfTI if advertised, one failed upload, one timeout, one report download, and one cleanup run.
9. Sanitize provenance and reports to avoid exposing absolute local paths or PHI-like filenames.
10. Document reviewer instructions with exact demo URL, token, supported file types, file-size limit, example cases, and expected runtime.

My current recommended deployment for Nature sub-journal review:

Use a **controlled reviewer demo** on a single Hong Kong/Singapore/Japan/US VM with Docker Compose: Nginx + FastAPI + Redis + one Celery worker + local disk storage + preloaded example data. Use a remote/private OpenAI-compatible Qwen endpoint if available, so the web VM can be CPU-only with 8-16 vCPU, 32-64 GB RAM, and 100-200 GB SSD. If local Qwen is mandatory, use a separate GPU VM running vLLM for the existing Qwen3-30B planner endpoint and keep web workers CPU-only. Enable reviewer-token auth, HTTPS, 50-100 MB upload limit, one active job per token, 30-60 min hard timeout, and 7-14 day cleanup.
