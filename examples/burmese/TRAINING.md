# Fine-tuning Whistle for Burmese: step by step

```
cactus/                              run every command from the repo root
  examples/burmese/scripts/prepare_data.py   download + clean + JSONL + tokens.txt
  examples/burmese/scripts/pseudo_label.py   auto-label VOA radio or your own recordings with Nara SAR + calibration
  examples/burmese/scripts/review.py         export a review sheet, import corrections as verified train/test
  examples/burmese/scripts/evaluate.py       real CER of a built .cact on a test set
  examples/burmese/TRAINING.md               this file
  examples/burmese/REPORT.md                 feasibility, models, costs
  data/  out/  checkpoints/  .venv/          generated, gitignored
```

**Patched Cactus.** The `burmese-whistle` branch of `~/Projects/cactus` fixes the Burmese error metric in `cactus/model/whistle_finetune.py` and adds a test.
- Without the patch, the CER that finetune prints at the end of training is wrong. Whisper's normaliser deletes Burmese vowel signs before scoring.
- Training itself is identical with or without the patch.

---

## Step 0: Environment (local machine)

```bash
cd ~/Projects/cactus
uv venv -p 3.12 .venv
uv pip install -p .venv/bin/python -e ".[train,mic]" datasets soundfile myanmartools
```
This machine has no CUDA, so use it for data prep, evaluation and smoke tests only. Do the real training on a GPU (step 2).

## Step 1: Build the data

**Every source the script knows** (`--sources` names):

| Tier | Source name | Hours | License | Flag |
|---|---|---|---|---|
| 1 real | `fleurs`, `slr80` | ~16 | CC-BY-4.0 / CC-BY-SA-4.0 | default |
| 2 synthetic | `bddc` (13 voices), `datarrx`, `datarrx2` (VoxCPM2 voices) | ~30 | CC-BY-4.0 | `--synthetic` |
| 2 synthetic | `myanmartts` (one voice, generator's data unclear) | up to 7,633 | CC0 claimed | `--myanmartts-hours H` |
| 3 auto-labelled real | VOA radio, labelled by `pseudo_label.py` | up to ~3,600 | Public domain (check) | `--extra FILE --min-confidence X` |
| 4 research | `nug` 366 h, `pvtv` 115 h, `cele` 46 h, `foeim1/2/3` 6 h, `mig` 3 h, `accent_en` (English) | ~540 | Claimed by uploaders; scraped | `--research-only` |

**Not included:**
- YODAS `my000`: its subtitles are English translations, not Burmese transcripts.
- JW Bible audio: whole chapters with no alignment, and copyrighted.
- Common Voice: has no validated Burmese clips.
- The Omnilingual corpus: has no Burmese.

```bash
# tier 1: real speech only, ~16 h, ~5 GB download
.venv/bin/python examples/burmese/scripts/prepare_data.py --out data/real

# tiers 1+2: + synthetic voices, optionally a slice of MyanmarTTS (streamed and shuffled, never the 2.3 TB)
.venv/bin/python examples/burmese/scripts/prepare_data.py --out data/mix --synthetic --myanmartts-hours 20

# + the 500 most common syllables as tokens (shorter sequences, more new embeddings to learn)
.venv/bin/python examples/burmese/scripts/prepare_data.py --out data/mix-syl --synthetic --syllables 500

# tiers 1+2+3: + confident VOA auto-labels (make them first, see step 1b)
.venv/bin/python examples/burmese/scripts/prepare_data.py --out data/big --synthetic \
    --extra data/voa/pseudo.jsonl --min-confidence 0.9

# everything, research only: cap the big scraped sets so the run fits in RAM
.venv/bin/python examples/burmese/scripts/prepare_data.py --out data/research --synthetic --research-only \
    --cap nug=60 --cap pvtv=30 --extra data/voa/pseudo.jsonl --min-confidence 0.9
```
`--cap SOURCE=HOURS` limits any source.

**How the splits are built:**

| File | Contents |
|---|---|
| `train.jsonl` | Everything selected: FLEURS train (95%), SLR80 train, and every tier 2, 3 and 4 source |
| `validation.jsonl` | FLEURS train 5% (held out by sentence) + SLR80 test. **Always real, tier 1 only.** |
| `test.jsonl` | FLEURS test: real, unseen speakers. **This is your benchmark for Whistle.** |
| `test_synthetic.jsonl` | BDDC test (unseen synthetic speakers). Use only as a secondary check. |

**RAM limit.** `stats.json` reports `train_ram_gb`, because Whistle keeps every training clip in memory (0.23 GB per hour). The script warns above 25 GB. Kaggle has about 29 GB, which is roughly 100 h of training audio.

### Step 1b: Auto-label VOA radio (tier 3)

VOA Burmese has about 3,600 h of public-domain radio but no transcripts. `pseudo_label.py` transcribes it with **Nara SAR**:
- Apache-2.0, CPU only.
- Downloads about 450 MB into `data/models/nara-sar` once, with checksums verified.
- Records a confidence score for every clip.

```bash
# 1. calibrate: which --min-confidence gives which error rate?
.venv/bin/python examples/burmese/scripts/pseudo_label.py --jsonl data/mix/test_synthetic.jsonl --out data/calib

# 2. label shards; re-running the same command resumes where it stopped
.venv/bin/python examples/burmese/scripts/pseudo_label.py --shards 0-9 --out data/voa --workers 6 --threads 4
```

**Shards.** `voa1` (the default) has 122 shards. Each is about 0.5 GB and about 27 h of speech. `--dataset voa2` is the 420 h set, split into two 12 GB shards.

**Speed** (measured on this Ryzen, 3 workers × 4 threads): **17–22× real time**. That's about 6 h of CPU time per 100 h of audio. The tier-2 synthetic voices also go faster with `--workers 6`.

**Calibration** (measured):
- On FLEURS test, Nara SAR scored **1.8% CER**. That's far too good to be real and almost certainly means FLEURS was in its training data. **Don't calibrate on FLEURS.**
- Calibrate on data it can't have seen instead: BDDC's held-out synthetic speakers, or better, an hour of your own recordings in a JSONL.

**What the VOA smoke run looked like:**
- Confidence p10/p50/p90 = 0.90 / 0.93 / 0.95.
- The labels were plausible, with visible errors, e.g. a garbled "VOA". Start at `--min-confidence 0.9` and adjust from the calibration table.

### Step 1c: Your own recordings (the most valuable data)

Any folder of Burmese speech works: interviews, calls, voice memos, at any length. Supported formats are wav, mp3, flac, ogg/opus, m4a, aac, webm and amr. The last few go through PyAV: `uv pip install av`.

```bash
# cut at pauses into 5–15 s chunks, then auto-label (resumable)
.venv/bin/python examples/burmese/scripts/pseudo_label.py --audio-dir ~/recordings --out data/mine --name mine

# human review: export a sheet (lowest confidence first)
.venv/bin/python examples/burmese/scripts/review.py export data/mine/pseudo.jsonl --out data/mine/review.csv
#   a Burmese speaker listens to each `audio` and sets `status`:
#   ok   = text is right
#   fix  = corrected text goes in `corrected_text`
#   bad  = unusable
#   empty = not reviewed

# import: verified rows are split by recording into train/test, so the same session never appears in both
.venv/bin/python examples/burmese/scripts/review.py import data/mine/review.csv --pseudo data/mine/pseudo.jsonl

# use it
.venv/bin/python examples/burmese/scripts/prepare_data.py --out data/big --synthetic \
    --extra data/mine/reviewed_train.jsonl \
    --extra data/mine/unreviewed.jsonl --extra data/voa/pseudo.jsonl --min-confidence 0.9
.venv/bin/python examples/burmese/scripts/evaluate.py data/mine/reviewed_test.jsonl --weights out/burmese.cact
```
- **Merge filter:** `--min-confidence` only drops rows below the threshold. Reviewed rows carry confidence 1.0, so they always pass.
- **Your benchmark:** `reviewed_test.jsonl` is the best test set you can have. It's real users, real microphones, checked text.
- **Cut quality:** cuts fall in the middle of the longest pause in each 5–15 s window. In a test, every sentence boundary inside a window was found. A sentence longer than 15 s still has to be cut mid-sentence.
- **Rights:** you need the speakers' permission to train on their voices.

**Licence caveat.** VOA staff work is public domain (17 U.S.C. §105). Contractor-voiced segments, news-agency clips and music beds may not be. Check before shipping commercial weights.

**Text cleaning:**
- Converts text to Unicode NFC and drops lines detected as Zawgyi (probability above 0.95).
- Removes zero-width characters.
- Puts all numbers in one form, Burmese digits ၀–၉, by default. Use `--digits ascii` or `--digits keep` to change that.

**Clip filtering:** clips must be 0.5–30 s. Transcripts longer than Whistle's 317-token text limit are dropped, and the count is reported.

**What to check:** look at `data/*/stats.json` for hours per split, clips dropped per source, and the license of each source.

**Smoke check (already run, passed):** `--limit 12` streams a few rows per split. The end-to-end run on this CPU used 22 clips, 1 epoch, batch 4:

| Stage | Result |
|---|---|
| finetune | 2 min 56 s; adds language `my` and 110 new token pieces |
| build | 9 s; 29.4 MB `.cact` with languages `en de fr es it nl pl my` |
| evaluate | CER 100%, as expected after 6 steps; output is still Latin gibberish |
| decode speed | **0.010× real time** on this Ryzen CPU (1.8 s for 191 s of audio) |

This proves the plumbing works. It says nothing about accuracy.

## Step 2: Pick a GPU

| Option | Cost | Notes |
|---|---|---|
| **Kaggle notebook** (T4) | free, ~30 GPU-h/week | 12 h session limit, ~29 GB RAM, phone verification for internet |
| RunPod / Vast RTX 4090 | ~$0.35–0.90/h | Faster, no session limit |
| Google Colab free (T4) | free, unreliable | Same commands as Kaggle |

**RAM.** Whistle loads all training audio into memory as float32, about 0.23 GB per hour of audio. On Kaggle that means:
- 16 h of real speech uses ~4 GB.
- The real + synthetic mix (~46 h) uses ~11 GB.
- Keep each run under about 80 h.

**Checkpoints.** The adapter is only saved at the **end** of a run. Size `--epochs` so the run finishes well inside the session limit: run 1 epoch first to time it.

## Step 3: Train on Kaggle (or RunPod)

Notebook cells, with Settings set to Accelerator **GPU T4** and Internet **on**:

```bash
# 1. get the branch (push it to your GitHub fork first: git push <fork> burmese-whistle)
git clone -b burmese-whistle https://github.com/<you>/cactus /kaggle/temp/cactus
cd /kaggle/temp/cactus
pip install -q -e ".[train,gpu]" datasets soundfile myanmartools
python -c "import jax; print(jax.devices())"        # must list a CUDA device

# 2. data
python examples/burmese/scripts/prepare_data.py --out /kaggle/temp/real

# 3. one epoch to measure speed and memory
cactus whistle finetune /kaggle/temp/real/train.jsonl /kaggle/temp/real/validation.jsonl \
    /kaggle/temp/real/test.jsonl --tokens /kaggle/temp/real/tokens.txt \
    --epochs 1 --batch-size 16 --lr 1e-2 --out /kaggle/working/run0.safetensors
```
- **No access to your fork?** `pip install "cactus-compute[train,gpu]"` from PyPI trains identically. Only the CER it prints at the end is wrong. Use step 5 for the real number.
- **Out of GPU memory?** Use `--batch-size 8`. Every clip is padded to 30 s, so batch size is the memory knob.

**Experiments, one per run.** Keep the run with the **lowest `val` loss**.

| Run | Data | Flags |
|---|---|---|
| A | `real` | `--epochs 5 --lr 1e-2` |
| B | `mix` | `--epochs 5 --lr 1e-2` |
| C | `mix-syl` | `--epochs 5 --lr 1e-2 --lora-rank 32 --lora-alpha 64` |
| D | best of A–C | try `--lr 3e-3` and more epochs if `val` is still falling |

- **What `--lr 1e-2` means:** it is Cactus's published setting for adding a new language (Portuguese: 106% → 30.5% WER from ~10 h). The default of `1e-4` is meant for adapting a language Whistle already knows.
- **What the log means:**
  - `step … loss` is training loss.
  - `epoch … val` is validation loss. If val starts rising while train loss keeps falling, the model is overfitting: use fewer epochs or more data.
- **Download:** save `/kaggle/working/*.safetensors` (a few MB each) to your machine.

## Step 4: Build the model

The build runs on CPU, so do it locally:

```bash
.venv/bin/cactus whistle build --lora runB.safetensors --out out/burmese.cact
# smaller decoder for phones: --layers 4 (any 2..8); evaluate each, accuracy drops as layers drop
```

## Step 5: Evaluate (the real number)

```bash
.venv/bin/python examples/burmese/scripts/evaluate.py data/real/test.jsonl --weights out/burmese.cact --show 5
.venv/bin/python examples/burmese/scripts/evaluate.py data/mix/test_synthetic.jsonl --weights out/burmese.cact   # secondary
```
- **What it prints:**
  - CER overall and per source.
  - Speed (× real time).
  - The worst clips.
- **Predictions file:** written next to the `.cact`.
- **Also test on your own audio.** Record 30–60 min of your target users: phone mic, conversational speech. Write it as a JSONL in the same format and run `evaluate.py` on it. FLEURS is read news, not chat.

**Decision gate:**

| CER on FLEURS test | Meaning | Next |
|---|---|---|
| > 40% | Base can't learn Burmese from this little data | Step 6, or stay on nara-sar |
| 15–40% | Learning, data-limited | Step 6 |
| < 15% | Usable | Test on your own audio, then ship on-device |

## Step 6: Scale up with pseudo-labels (when step 5 is data-limited)

1. Label VOA shards with `pseudo_label.py` (step 1b). 10 shards give about 270 h before filtering.
2. Rebuild the data with `--extra data/voa/pseudo.jsonl --min-confidence <from calibration>`. Then repeat steps 3–5.
3. **Keep real speech visible.** Validation and test stay tier-1 real speech automatically. If auto-labelled hours swamp the real 16 h, cap them by raising `--min-confidence` or labelling fewer shards. A rough start is ≤ 5× the real hours.
4. **RAM.** Each 100 h of training audio needs about 23 GB.
   - Kaggle fits about 100 h.
   - Beyond that, use a RunPod or Vast box with 64–128 GB RAM.
   - `cactus whistle finetune` can't resume from an adapter, and it loads all audio up front. So a bigger dataset needs a bigger machine; it can't be split across runs.
5. **The auto-labeler sets a ceiling.** Whistle learns Nara SAR's mistakes too. Expect Whistle to land above Nara SAR's own error rate on real speech. Measure both on your own recordings with `evaluate.py` (Whistle) and `pseudo_label.py --jsonl` (Nara SAR).

## Notes and caveats
- **Licenses:**
  - SLR80 is share-alike (CC-BY-SA). Get legal advice before shipping weights trained on it commercially, or rebuild without it: `--sources fleurs`.
  - CC-BY sources need attribution. `stats.json` lists them.
  - **Tier 4 (`--research-only`) is not for commercial weights.** It's media scraped from YouTube and TikTok, and the license is the uploader's claim. NUG and PVTV content is also politically sensitive inside Myanmar. Keep any model trained on it separate.
  - MyanmarTTS claims CC0. But it's one cloned voice from a generator whose training data isn't documented.
- **Synthetic speech:** keep it at or below ~50% of training hours. Never benchmark on it.
- **Spaces:** Burmese spacing is inconsistent across sources. CER ignores spaces, so this does not affect the score.
- **Interpreter crash at exit:** `Fatal Python error: PyGILState_Release` can appear when `prepare_data.py --limit` exits with streaming threads still alive. The output files are already written by then, so it is harmless.
