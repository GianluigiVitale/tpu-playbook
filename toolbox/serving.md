# toolbox / serving

This page covers serving: engines and their OpenAI-compatible servers, chat UIs, routers and fleets, overlay patchers,
deterministic generation, API test suites, and the environment bootstraps that serving needs. Repo keys and refs are in
[README.md](README.md).

Rules these tools encode:

- **Readiness is one real short completion** with non-empty content and a stop reason. `/health` returning 200 is not
  readiness.
- **0 backend compiles after READY.** See TOOL-compile-observer in [compile-hlo.md](compile-hlo.md).
- **Test request isolation under concurrency.** Two failures came from requests interfering: content leaked between
  concurrent requests, and requests shared one state slot.
- **vLLM does not run on v4** (mxu #7, ops-infra #40). On v4 the options are tpu-inference, stock vllm-tpu 0.30 with an
  overlay, or a native JAX engine.

---

## TOOL-glm-engine: native JAX/Pallas GLM-5.x engine with OpenAI API and chat UI

- **What**:
  - The engine runs on a WS32 mesh, `("expert","feature")` = 8×4, with FP8 grouped-matmul and sparse-MLA Pallas
    kernels and a sharded-state loader.
  - Resident sessions keep the workers loaded. Requests arrive as files in `inbox/`, and each request gets a fresh
    cache.
  - The server listens on loopback only. It serves `/v1/chat/completions` (buffered or SSE, with tools) and
    `/v1/models`. The Bearer key lives in `<state>/api-key` with mode 600. Host and Origin checks plus an `X-GLM-UI`
    header protect against CSRF.
  - A static chat UI comes with a conversations store.
- **Path**: GLM `glm_tpu/` (engine `glm_tpu/engine/`, server `glm_tpu/entrypoints/serve/{server,http_handler,job_queue,security}.py`,
  OpenAI layer `glm_tpu/entrypoints/openai/{serving_chat,serving_models,chat_utils,tool_parser,protocol}.py`, UI
  `glm_tpu/entrypoints/ui/{conversations.py,static/index.html,static/app.js,static/style.css}`), docs `docs/API.md`,
  `docs/UI.md` @ `main 005cd6b3`.
- **Maturity**: production (released v1.0.x on the v4-64).
- **Caveats**: To reuse it for another model, replace the model ids, the template mapping (`chat_utils.py`), the
  tool-call parser, and the reasoning/final split (`outputs.final_channel`).
- **Incidents**:
  - glm #36: eight concurrent conversations hit a TPU OOM at decoder compile.
  - glm #20: the gate orchestrator's health probe checked a different engine.
  - glm #24: TP-32 decode was collective-bound, which led to the engine rewrite.
- **Evidence**: `notes/u1-glm-tpu-methodology.md` §2, §10; `notes/playbook-src/glm.md` "Tooling inventory".

## TOOL-ergo-server: FastAPI OpenAI server and minimal chat page (production)

- **What**:
  - The FastAPI app serves `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health` and `/metrics`. It has
    bearer auth, SSE streaming and cancellation on disconnect.
  - `ui.py` serves a minimal browser chat page at `/`.
  - `chat.py` reproduces the chat template exactly.
- **Path**: ERGO `ergo_tpu/serving/{openai_server,ui,chat,parse,protocol,tokenizer}.py`, tests `tests/serving/` (fake
  engine).
- **Maturity**: used on the pod (2026-12-05: L5 v2 serving acceptance, smoke 3/3 and CPU-oracle judge of every
  batched serving output 869/869 PASS).
- **Evidence**: module docstrings.

## TOOL-q27-overlay: anchored, idempotent patcher for installed tpu-inference/vllm

- **What**: It patches the installed tpu-inference and vllm. Every patch is anchored on exact text, and running it twice
  changes nothing. The patches cover:
  - RPA v4 tiles, GDN VMEM and split-state windows;
  - uni hybrid hooks and the MTP rollback set;
  - structured-output order and speculative logprobs;
  - W8A16 with int round-to-nearest;
  - the no-ViT path.

  `--check` verifies the patches without applying them, and the patch-set hash joins the compile-cache key.
- **Path**: Q27 [private notes: Qwen3.8-27B].
- **Maturity**: production. It is pinned to vllm-tpu 0.30.0.
- **Caveats**:
  - Patching in place through a uv hardlink cache poisoned the cache. Install venvs in copy mode.
  - A safer pattern for one kernel is `pinserve_rpa.py`: check the wheel sha, patch the text, exec it as a new module
    (see [kernels.md](kernels.md)).
- **Incidents**:
  - qwen B11: uv cache poisoned.
  - qwen B9: grammar bitmask rows were applied in the wrong order, causing HTTP 500 at 2 or more concurrent requests.
  - qwen B10: `--language-model-only` crashed at warm-up.
  - qwen B6, B7 and B8: the MTP failures.
- **Evidence**: `notes/playbook-src/qwen.md` "Tooling inventory" and incidents B6-B11.

## TOOL-q27-router-fleet: least-outstanding-requests router and per-host fleet

- **What**: `router.py` is a least-outstanding-requests proxy with streaming, health checks and connect-retry.
  `fleet.sh` starts one replica per host plus the router, and stops them by PID and cmdline. `chat_template.py`
  derives the chat template (default effort, aliases, preserve_thinking) and asserts each replacement exactly.
- **Path**: Q27 [private notes: Qwen3.8-27B].
- **Maturity**: production. With 7 replicas it reached 12,921 tok/s at concurrency 448, 262k context, and lossless MTP
  at 2.29 times [reported].
- **Incidents**: qwen B16 (`setsid ... &; $!` is not the router's PID); qwen B19 (an unexplained engine crash under
  concurrency, still open).
- **Evidence**: `notes/playbook-src/qwen.md` header and "Tooling inventory".

## TOOL-api-suites: OpenAI and Anthropic API conformance and concurrency tests

- **What**:
  - `api_suite.py` is a stdlib-only API test suite for OpenAI and Anthropic.
  - `sdk_smoke.py` is an SDK smoke test.
  - `structured_concurrency.py` reproduces a concurrency bug in structured output.
- **Path**: Q27 [private notes: Qwen3.8-27B].
- **Maturity**: production.
- **Incidents**: qwen B9.
- **Evidence**: `notes/playbook-src/qwen.md` "Tooling inventory".

## TOOL-v41-serving: DSV4.1 serving module, OpenAI server and serving recipe

- **What**:
  - `dsv41_serve.py` is the serving module. It also contains the compile-cache monitor and the per-host cache write.
  - `serve_api.py` is the OpenAI server. It runs on the rank-0 host.
  - `gate_llm.py`, `compare.py`, `cmp_ref.py` and `ref_forward.py` gate and compare the served output.
  - `serving_recipe.md` is a one-page reproducible recipe for DSV4-Flash on v4, with its landmines. It is the best
    single entry point.
- **Path**: FORK [private notes: tpu-inference fork]; MOE [private notes: deepseek-v4-port].
- **Maturity**: production (24 chips over DCN). The 32-chip ICI plan was prepared but never run.
- **Incidents**:
  - deepseek #36: concurrent requests leaked content between requests.
  - deepseek #17: per-rank KV-block starvation under DPScheduler.
  - deepseek #11: the HBM cap, and the non-addressable `prompt_logprobs` fetch.
  - deepseek #20: an HBM OOM crash wedged the pod.
  - deepseek #24: `max_num_batched_tokens=128` gives `RuntimeProgramAllocationFailure`.
- **Evidence**: `notes/playbook-src/deepseek.md` "Tooling inventory"; `notes/k3-deepseek.md` §1.6.

## TOOL-dp-kv-warning: startup warning for per-rank KV starvation

- **What**: `DPScheduler._warn_if_per_rank_kv_insufficient` warns at startup when one rank's KV blocks cannot hold the
  configured context.
- **Path**: FORK [private notes: tpu-inference fork].
- **Maturity**: production (proven).
- **Incidents**: deepseek #17.
- **Evidence**: `notes/playbook-src/deepseek.md` "Tooling inventory".

## TOOL-gen-greedy: deterministic vLLM-TPU generation runner

- **What**:
  - It pins the engine knobs: prefix caching, KV dtype and seed policy.
  - Writes are atomic.
  - `meta.json` records preemptions.
  - It exits hard after the outputs are written, which avoids the teardown hang.
- **Path**: SD [private notes: mxu-numerics].
- **Maturity**: production (v5e/v6e).
- **Caveats**: Quantized vLLM-TPU serving is not reproducible run to run under batching. Log the effective engine
  config, not the requested one.
- **Incidents**:
  - mxu #1: teardown hangs and keeps the TPU.
  - mxu #3: back-to-back engines fail with "Engine core initialization failed".
  - mxu #4: KV block-size unit mismatch.
  - mxu #5: defaults changed silently between versions.
  - mxu #6: the default flax_nnx backend rejects FP8/INT8 compressed-tensors.
- **Evidence**: `notes/playbook-src/mxu.md` "Tooling inventory".

## TOOL-pinserve: order-pinned vLLM-TPU serving through a monkeypatch

- **What**: It pins the MXU accumulation order of vLLM-TPU serving through a monkeypatch, at the level set by
  `MXU_PIN_LEVEL`. `capture_traj_margins.py` captures teacher-forced margins from `prompt_logprobs` over served
  trajectories.
- **Path**: SD [private notes: mxu-numerics].
- **Maturity**: research. It has a pre-registered result.
- **Evidence**: `notes/k5-mxu.md`; `notes/playbook-src/mxu.md` "Tooling inventory".

## TOOL-study-a-controller: matrix serving controller with ledger and safe teardown

- **What**:
  - It keeps a ledger of serving runs and has a schema gate.
  - Teardown uses `setsid` and `killpg`.
  - `ckpt_present()` retries, to cope with gcsfuse listing lag.
  - It does LlamaGuard scoring and cross-architecture comparisons.
- **Path**: DS [private notes: study-a].
- **Maturity**: production (2 papers).
- **Incidents**: ops-infra #22 (back-to-back vLLM processes); ops-infra #23 (teardown hang, then a reaper that killed a
  live engine); ops-infra #19 (flax_nnx Qwen2 crash under transformers 5.x).
- **Evidence**: `notes/k6-ops.md` §2(d).

## TOOL-serving-supervisor: single-instance supervisor with real readiness

- **What**: A `flock` keeps it to a single instance. It starts a service only when the restore markers exist, backs
  off 30 s after an exit, and appends logs. Readiness means one real completion.
- **Path**: GSV [private notes: side project].
- **Maturity**: production on a GPU pod. The pattern is generic.
- **Caveats**: It reads a secrets file on the pod. Copy the pattern, never the file.
- **Evidence**: `notes/h1-glm-family.md` item 42; `notes/LESSONS.md` §6 #17.

## TOOL-env-bootstrap: pinned source build of vLLM / tpu-inference / JAX

- **What**: It builds vLLM, tpu-inference and JAX from source at pinned versions and applies the patch stack.
  `build_vllm_lkg.sh` builds the vLLM LKG as an editable install with `--no-deps`.
- **Path**: QT [private notes: qwen-flash-v6e];
  MOE [private notes: deepseek-v4-port].
- **Maturity**: production (QT: v6e, August 2026 pins; MOE: DSV4).
- **Caveats**:
  - `requirements/tpu.txt` clobbers an editable fork.
  - System Python can resolve a broken legacy vllm-tpu.
  - Upstream model support lags.
- **Incidents**: qwen A9; qwen A11 (the vLLM constructor probes a CUDA selector before the TPU OOT layer); qwen C3;
  ops-infra #17.
- **Evidence**: `notes/playbook-src/qwen.md` "Tooling inventory"; `notes/k3-deepseek.md` §4.

## TOOL-upstream-prs: upstream PR candidates for tpu-inference

- **What**:
  - pr01: a storage-release fix.
  - pr02 delegates the generic cache spec. It has not been submitted.
- **Path**: QPR [private notes: qwen-flash-v6e]; QT [private notes: qwen-flash-v6e].
- **Maturity**: pr01 is ready, pr02 is pending.
- **Caveats**: The owner submits upstream PRs, not agents. An outside contributor cannot trigger the upstream CI.
- **Incidents**: qwen A10 (`resize_(0)` on non-resizable storage); qwen C1 and C2 (CI label; the private repo is not a
  GitHub fork).
- **Evidence**: `notes/playbook-src/qwen.md` section C and "Tooling inventory".

