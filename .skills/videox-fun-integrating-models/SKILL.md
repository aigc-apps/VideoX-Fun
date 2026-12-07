---
name: videox-fun-integrating-models
description: Integrate or port a diffusion model, training or inference algorithm into VideoX-Fun. Use when adding a model family or adapting an algorithm such as GRPO or distillation to an existing family, including the relevant trainers, launchers, inference paths and documentation.
---

# Integrating Models into VideoX-Fun

## Core rule: reuse the closest working implementation

First identify the requested scope and the closest existing family and task. Read its real training or inference entry, launcher and documentation; for an algorithm port also identify the explicitly requested source repository and revision. Preserve the family’s organization, function order, public arguments, behavior and advantages while changing only what the target task requires.

Search for and reuse existing components and helpers before adding code. Keep algorithm-specific training logic where comparable trainers keep it; do not introduce an extra trainer, one-use utility, framework or pipeline change solely to reorganize code. Put a helper in a shared module when it is genuinely shared; import it from `videox_fun.utils` when exported there. Do not force an unrelated family into another family’s structure.

For a new model family, use the relevant model, pipeline, config, inference and training examples below. For an algorithm added to an existing family, extend the relevant `train*.py` and its launcher/docs only as needed. Do not automatically create `train.py`, model classes, pipelines, configs or extra documents.

## Repository layout (where each layer lives)

| Layer | Location | What it is |
|-------|----------|------------|
| Model definitions | `videox_fun/models/<family>_*.py` | Transformer / VAE / text-audio-image encoders. Diffusers `ModelMixin`+`ConfigMixin`, `@register_to_config`, custom `from_pretrained`. |
| Model registry | `videox_fun/models/__init__.py` | Imports every model class. Update when exporting a new model class. |
| Inference pipelines | `videox_fun/pipeline/pipeline_<family>*.py` | `<Family>Pipeline(DiffusionPipeline)` with `__call__`. |
| Pipeline registry | `videox_fun/pipeline/__init__.py` | Imports every pipeline + aliases. Update when exporting a new pipeline. |
| Configs (optional) | `config/<family>/*.yaml` | OmegaConf YAML for civitai/custom layouts; a standard diffusers-layout checkpoint can load without one. |
| Inference entry scripts | `examples/<family>/predict_*.py` | User-facing, config-block-at-top runnable scripts. |
| Inference services | `examples/<family>/{app.py,launch_api.py,post_infer*.py}` | Gradio UI / API server / batch inference. |
| Training scripts | `scripts/<family>/train*.py` | `train.py`, `train_lora.py`, `train_control.py`, `train_distill.py`, ... |
| Training launchers | `scripts/<family>/train*.sh` | `accelerate launch` / DeepSpeed command with full arg list. |
| Training docs | `scripts/<family>/README_TRAIN*.md` | Use the task’s existing `README_TRAIN*.md` naming and bilingual pairing. |
| Shared: schedulers/utils | `videox_fun/utils/` | `fm_solvers`, `fm_solvers_unipc`, `lora_utils`, `fp8_optimization`, `group_offload`, `utils.py`. |
| Shared: distributed | `videox_fun/dist/` | `fsdp.shard_model`, `fuser.set_multi_gpus_devices`, `<family>_xfuser` sequence-parallel attention. |
| Shared: data | `videox_fun/data/` | Datasets (`ImageVideoDataset`, `VideoDataset`, ...) + bucket/aspect-ratio samplers. |
| Demo / test datasets | `datasets/X-Fun-*-Demo/` | Ready-made smoke-test data, downloaded via `modelscope download --dataset PAI/<name>`; each ships several `metadata*.json` variants. A default for compatible smoke tests; user-specified data and prompt-only tasks take precedence (reference.md §8). |
| Preprocessing (data gen) | `scripts/<family>/generate_*.py` / `train_preprocess.py` (+ `.sh`) | Offline multi-GPU generation of cached training data (latents / ODE pairs / embeddings) → per-sample `.safetensors` + `outputs.json`, loaded by `ImageVideoSafetensorsDataset`. |
| ComfyUI nodes | `comfyui/<family>/nodes.py` | Optional node integration mirroring the pipeline. |

## Integration workflow

1. **Establish scope and baselines.** Identify the requested model, algorithm, source revision and target family. Read the closest relevant implementation end-to-end, including its function order, data contract, optimizer, validation cleanup, distributed handling and save/load hooks. Record which files and existing behavior must remain intact.
2. **Plan once by behavior.** Compare the source algorithm and target training/inference lifecycle. List applicable scenarios and invariants before editing: data modality and conditioning, scheduler/timesteps and stochasticity, precision and gradient flow, supported distributed backend, validation, checkpoint save and real resume. Distinguish upstream differences that are intentional from defects; don't mask NaN/Inf.
3. **Implement the smallest compatible change.** Port into the closest existing script using its structure and shared helpers. Add new model/pipeline/config layers only if required by the requested integration. Keep existing resource cleanup, progress reporting, checkpoint hooks and placement unless a demonstrated incompatibility requires a change. Honor `seed=None` through the existing training seed helper when available.
4. **Align user-facing files.** Update only the relevant launcher and bilingual task READMEs, following the closest family’s section order, defaults and commands. Use direct, portable paths and concise output directories; avoid adding an unconditional resume or new flags unless requested.
5. **Verify once against the planned scenarios.** Run the automated checks below, discover and run relevant existing tests, and use the applicable numerical, runtime and distributed checks in [reference.md](reference.md#existing-family-algorithm-port-and-one-pass-verification). Create isolated probes only where existing tests do not cover a necessary behavior. Group confirmed issues by cause and recheck affected scenarios after fixes. Report what actually ran and what remains unverified; a static check, training completion or files on disk alone does not prove numerical correctness or successful resume.

Run the bundled read-only checker (Python ≥ 3.9) from the target repository root. Set the base to the revision before the integration and select only relevant files or directories; omit either comparison option if it does not apply:

```bash
python -B /path/to/videox-fun-integrating-models/scripts/check_integration.py \
  --base <before-integration-commit> \
  --compare-scripts scripts/<family>/train_<task>.py scripts/<family>/train_lora.py \
  --compare-docs scripts/<family>/README_TRAIN_<task>.md scripts/<family>/README_TRAIN_<task>_zh-CN.md \
  -- scripts/<family> videox_fun/<affected-path>
```

It checks changed staged, working-tree and untracked files, Python/shell syntax, whitespace and conflict markers, selected trainer structure/cleanup and bilingual headings/commands. Changed `README_TRAIN*.md` files are paired with their corresponding English/Chinese file automatically when both exist; use `--compare-docs` for other pairs. Structural differences and deep imports are review hints, not automatic bugs. It does not run training or establish algorithm correctness. Do not make a costly distributed run unless requested or justified by the changes and available resources.

## Reuse inventory

Search the current checkout before use; import exported helpers from `videox_fun.utils`:
- Schedulers, LoRA creation/merge/export, quantization, `apply_gpu_memory_mode`, video/image IO and tensor helpers.
- Training helpers such as `create_optimizer`, `initialize_training_seed` and `PauseAwareTqdm` when present and suitable.
- `videox_fun.data` datasets and samplers, including `TextDataset` for prompt-only tasks.
- `videox_fun.dist` distributed inference/FSDP helpers and existing family implementations.

Use the repository’s existing checkpoint, sampler and validation mechanisms; preserve their behavior across supported backends instead of building a parallel system. Check the current helper’s contract and ordering with FSDP, quantization, compilation, offload and LoRA rather than assuming every combination is interchangeable.

## Conventions and single-pass verification

- Follow the closest real family’s script bootstrap, naming, options, resolution and data contracts. A config, registry export, two checkpoint formats, extra inference code or offline preprocessing is needed only when the integration actually requires it.
- Use the user’s specified data, hardware, backend and test scope. Otherwise choose a compatible repository demo for end-to-end smoke tests; small synthetic inputs are appropriate for isolated numerical or edge-case checks. Prompt-only training does not require image/video paths.
- Align the corresponding English and Chinese task docs and their runnable commands with existing family docs. Do not invent extra documents or change user-facing organization without a reason.
- For training changes, review the algorithm’s grouping, loss/gradient paths, timestep and VAE semantics, conditioning and data flow against the chosen source. Check applicable fixed/bucketed shapes, `seed=None`, validation and cleanup, progress reporting, mixed precision and the requested distributed backend. Investigate nonfinite values rather than suppressing them.
- Where save/resume is in scope, exercise a real save and continue training from that checkpoint; verify model and optimizer/progress state as applicable, finite loss and trainable parameter updates. Check the actual files and run logs, and state whether resume was really tested. Preserve existing checkpoints and do not infer resume success from save success.
- Run the combined automated check once after implementation, then targeted runtime/semantic tests for the affected branches. After a fix, rerun the failed or affected checks; avoid endless repeated audits without new evidence.

## Additional resources

- Detailed file-by-file conventions, class/method shapes, and the model-loading internals: [reference.md](reference.md)
- **Dataset & sampler selection matrix** (which `videox_fun.data` dataset/loader each training task uses), **demo-dataset / metadata-variant selection matrix** (which `datasets/X-Fun-*-Demo` to smoke-test with), **inference task matrix** (which pipeline each `predict_<task>.py` uses), and **multi-GPU preprocessing patterns**: [reference.md](reference.md) §8–§10
- Concrete skeletons for a new model family (config YAML, inference, pipeline and training): [examples.md](examples.md)
- Read-only change and structure checks: [scripts/check_integration.py](scripts/check_integration.py)
