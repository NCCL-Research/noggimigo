# Noggimigo FT-001 adapter

This directory contains the saved LoRA adapter artifacts from experiment FT-001.

**Base model:** `Qwen/Qwen3-0.6B`  
**Adapter type:** LoRA  
**Rank:** 8  
**Alpha:** 16  
**Dropout:** 0.05

## Included files

- `adapter_model.safetensors` — adapter weights (20,236,472 bytes).
- `adapter_config.json` — PEFT adapter configuration.
- `tokenizer.json` and `tokenizer_config.json` — tokenizer assets.
- `chat_template.jinja` — chat template.

The adapter is not a standalone model. Load it over a compatible Qwen3-0.6B base model with PEFT. FT-001 did not record a pinned base-model revision; FT-002 therefore pins its comparison base revision and records this missing training-lineage detail as a reproducibility limitation.

Do not describe this artifact as a validated tutoring improvement. FT-001 was a five-example, one-epoch technical smoke test with no held-out evaluation examples. See [FT-001 experiment notes](../../experiments/FT-001/README.md).
