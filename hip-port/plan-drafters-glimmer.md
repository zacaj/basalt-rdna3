# Plan: the downloaded drafters and Muse Glimmer files (2026-12-25)

User approved all of these.  One item at a time, each ending with its test, DONE.md entry and a local commit.

## 0. DeepSeek `code` recheck
More samples of the baseline run (38 tok/s against 43-44 on 12-22, same config).  `~/tmp/llama-ab/ds41-rerun-1225/`.

## 1. Inkling-2 DSpark from `mtp.safetensors`
The pack's drafter is a Q8_0 GGUF rounded to BF16.  Put the BF16 original into a copy of the pack, A/B/B/A on
code / prose / code-25k with acceptance.  Keep it only if acceptance or tok/s is clearly better.
`~/tmp/llama-ab/drafters-1225/`.

## 2. Inkling-2 DFlash2
- Converter: `dspark_graft.py --dflash2 DIR --config config.json` appends a `dflash2/weights` section, taking the
  tensor map from `checkpoint_inkling2.Dflash2`; `--replace` drops a DSpark drafter first.
- Engine (HIP): no NVFP4 window GEMM.  Keep the matrices as Q8 planes (`wgemm::q8_planes`, `Format::Q8`), the head
  screen too in place of `fp4_dense`.
- Check: served greedy replies with drafting on and off; `inkling2_dflash2_parity` for the non-FP4 kernels.
- Keep as an option only if it loses to DSpark.

## 3. Muse Glimmer IQ3_XXS
The Q4_K route assumes one tensor type.  Survey the GGUF's per-tensor types, then: converter records them, the loader
and the window / decode products take each matrix's type (the MMQ and matvec kernels for IQ types already exist for
qwen4exp / qwen35).  Check: logits / greedy replies against llama.cpp on the same GGUF, then bench against Q4_K.

## 4. Muse Glimmer vision
Converter takes `--mmproj` for museglimmer, the loader stops marking Q4_K packs text only, and the vision path runs
on HIP.  Check: the same image and question in llama.cpp and basalt.
