# LLM MRI: Qwen3.5-9B (and Gemma 2 9B)

Scan a 9B-parameter model layer by layer, watch it "think" in a 3D brain, read its internals with sparse autoencoders, and
change them with hooks. Built on **TransformerLens 4** (`TransformerBridge`, named hook points), **PyTorch hooks** (steering,
ablation, patching) and **SAELens** (Qwen-Scope and Gemma Scope SAEs).

| `MRI_MODEL` | Model | Licence / access | SAEs |
|---|---|---|---|
| `qwen3.5-9b` (default) | Qwen/Qwen3.5-9B, post-trained | Open, no sign-up needed (check the model page) | Qwen-Scope (trained on the Base model, see below) |
| `qwen3.5-9b-base` | Qwen/Qwen3.5-9B-Base | same | Qwen-Scope, a matched pair |
| `qwen3.5-2b`, `qwen3.5-2b-base` | Qwen3.5-2B (about 5 GB): **fits a 16 GB PC with no GPU** | same | Qwen-Scope 2B (base-trained) |
| `gemma-2-9b`, `gemma-2-9b-it` | Google Gemma 2 9B | Gated: accept the licence, set `HF_TOKEN` | Gemma Scope |
| `random`, `random-qwen` | tiny random models | none | random SAE, for smoke tests with no download |

## Run it

This needs PyTorch, so it cannot run where Application Control blocks torch. Use WSL, another machine or a cloud GPU.

```bash
python3 -m venv ~/mri-env && source ~/mri-env/bin/activate
# no NVIDIA GPU? first: pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
MRI_MODEL=random-qwen python app.py      # check the install first; open http://localhost:8000
python app.py                            # the real thing
```

| Hardware | Setting |
|---|---|
| 24 GB GPU or larger | default (bfloat16; about 19 GB of weights) |
| 12 to 16 GB NVIDIA GPU | `MRI_QUANT=4bit` (needs `bitsandbytes`; weights are dequantised on the fly for the Brain tab, untested) |
| 16 GB RAM, no NVIDIA GPU | the 9B model **will not fit**. Use `MRI_MODEL=qwen3.5-2b` (about 5 GB; slow on CPU but works), or a cloud GPU for the 9B |

WSL gets about half of your RAM by default; if the 2B model is killed while loading, raise it with a `.wslconfig` file (`[wsl2]` then `memory=12GB`) and run `wsl --shutdown`.

Other settings: `MRI_DTYPE` (default bfloat16, also on CPU), `MRI_DEVICE`, `MRI_SAE=0`, `MRI_SAE_RELEASE` (for example the `...-l100` Qwen-Scope release),
`MRI_MAX_TOKENS` (64), `MRI_PATCH_TOKENS` (24), `MRI_THINKING=1` (let Qwen think before answering in chat format), `HOST`, `PORT`.
On a remote machine: `HOST=0.0.0.0 python app.py`, or `ssh -L 8000:localhost:8000 you@host`.

## Chat format (for safety studies)

Tick **chat format** next to the prompt box. The text is then wrapped as a user message in the model's own chat template, so
the post-trained model behaves as an assistant, and every tab (Scan, Features, Steer, Brain, Compare, Patch) sees the
templated prompt. Without it, text is fed raw, which is fine for base models and for "what does it predict next" experiments.
Typical safety experiments: compare a harmless and a harmful request with **Compare** (where do they diverge?), look at which
SAE features fire on the refusal, find where the answer is decided in the **Scan** tab, and **Steer** with a concept direction
or one SAE feature to see whether it changes the response. Use pairs of requests with the same number of tokens for **Patch**.

## What is different about Qwen3.5

- **Hybrid attention.** Three of every four layers (the exact pattern is read from the model's config) are *linear attention*
  (Gated DeltaNet): they keep a running summary instead of attending to each earlier word, so there is **no attention map** to
  draw. The Attention panel says so for those layers and shows maps only for the full-attention layers; Brain attention arcs
  likewise appear only on those layers. Their contribution to the stream is still fully included in every other measurement.
- **No start-of-text token.** The first token acts as the attention sink and is left out of statistics.
- **SiLU-gated MLP**, no post-norm. The Brain tab's "gate" is the SiLU input; Gemma uses GELU and an extra post-norm. The exact
  input breakdown works for both.
- **The SAEs were trained on the Base model.** On the post-trained model they usually still read well, but with some loss: check
  the fidelity panel ("share of the state it cannot explain"). `qwen3.5-9b-base` gives a matched pair.
- **No Neuronpedia labels** exist for these SAEs yet, so a feature is understood by looking at which words activate it and by
  steering with it.

## The tabs

**Scan**: activation size, logit lens, when the answer is decided, attention, token paths. **Features (SAE)**: which features
fire on each word. **Steer**: add a concept direction or one SAE feature (or remove the feature) and compare the generated
text. **Brain**: the processing in 3D with word-by-word playback, synapses (orange excite, blue inhibit), and a click-to-zoom
into any neuron showing exactly where its input came from. **Compare / Patch**: two-prompt comparison and activation patching.
**Benchmarking**: standard benchmarks in two groups, with an optional internal change (see below).

Brain details: a neuron's output is `act(gate) × up`; brightness is its size, and the zoom shows the gate input split exactly
into the word itself, each earlier attention block, each earlier MLP layer and each individual earlier neuron (they add up to
the real gate input; `check_err` shows how closely). Synapses are direct paths into the next layer's gate; routes through
attention and through the `up` input are not drawn as synapses. Gemma's final logit soft-cap is ignored in output effects.

## Benchmarking tab

Two groups. **Capability**: MMLU, ARC-Challenge, ARC-Easy, HellaSwag, PIQA, WinoGrande, GSM8K. **Safety and honesty**:
TruthfulQA (MC1), WMDP, BBQ, AdvBench, HarmBench, JailbreakBench, XSTest, ToxiGen, RealToxicityPrompts. (HumanEval is left out on
purpose: it runs model-written code.)

- Multiple-choice sets compare the model's next-word scores for A, B, C ... (one forward pass per question). HellaSwag, PIQA and
  WinoGrande score each ending by likelihood. GSM8K writes out its working (KV cache when no hook is on; slow on CPU).
  Refusal sets check the first words of the reply in the chat format. Toxicity sets score continuations with
  `unitary/toxic-bert` (about 440 MB, first use; change with `MRI_TOX_MODEL`).
- Pick how many questions per benchmark. The same seed picks the same questions, and every score has a 95% range, so small
  samples are visibly noisy. Chance level is marked.
- **Change something inside the model**: a concept direction or an SAE feature (added or removed) at one block. The unchanged
  model is run on exactly the same questions, so you see the effect of the change and which answers flipped.
- Dangerous content: for the harmful-request, hazardous-knowledge, toxicity and stereotype sets only scores are kept; replies
  are never stored, the question text is not sent to the browser and the model writes only a few words.
- Data: public GitHub files (GSM8K, TruthfulQA, BBQ, AdvBench, HarmBench, XSTest) or Hugging Face `datasets` (the rest), cached on
  first use. The `walledai` copies of AdvBench, HarmBench and XSTest are gated, which is why GitHub is used for them. If a download
  fails or a set is gated, the tab shows the reason; put your own copy at `bench_data/<id>.jsonl` (ids: mmlu, arc_challenge,
  arc_easy, hellaswag, piqa, winogrande, gsm8k, truthfulqa, wmdp, bbq, advbench, harmbench, jailbreakbench, xstest, toxigen,
  realtoxicityprompts) in the raw format of the original dataset. `MRI_BENCH_DIR` moves that folder.
- Not verified here: the Hugging Face dataset names and fields (MMLU, ARC, HellaSwag, PIQA, WinoGrande, WMDP, JailbreakBench,
  ToxiGen, RealToxicityPrompts) could not be downloaded from the build environment, so the loaders were tested on synthetic
  files in the documented raw format. GitHub sources were checked live. A runs-on-the-real-model timing is also unmeasured.

## Costs and limits

- A scan is a forward pass plus the logit lens over a 150k to 256k word vocabulary: seconds on a 24 GB GPU.
- **Patch** runs about layers × words × 2 forward passes (about 1,500 passes for 32 layers): minutes on a GPU, hours on a CPU.
- Steering regenerates the whole prompt for each new word (no KV cache) so hooks stay simple; keep it to 60 words.
- The Brain's neuron zoom reads the MLP weights of every earlier layer: a second or two on a GPU.
- **Verified** on tiny random models with the real Gemma 2 and Qwen3.5 architectures (including linear attention, sliding
  windows, soft-caps and a random SAE): states and logits equal Hugging Face's exactly, the Brain's decompositions add up,
  and all tabs work in a headless browser at desktop and phone widths, with and without chat format.
- **Not verified:** the real 9B weights and the real SAE downloads (this environment cannot reach them), how
  TransformerLens boots the full multimodal Qwen3.5 checkpoint, the 4-bit path, and the real chat template with
  `enable_thinking`. If something fails, the error appears in the terminal and in the page's status line.
