# Burmese Real-Time Voice Agent: STT + TTS Feasibility, Steps, Costs

Date: 2026-12-08. Scope: a Muse-like Burmese voice agent built on top of an existing hosted-LLM agent.

**Constraints**
- Models: own models only, commercial use, licenses must allow it.
- Budget: under $1k to build, under $50/mo to host.
- Latency: under 1 s end-to-end.
- Schedule: MVP in under 1 month. Solo developer plus AI agent.
- Users: people in Myanmar on phone mics, plus diaspora.

**How claims are marked**
- ✅ verified by me (local test or primary source)
- 📄 sourced from research (URL given)
- ⚠️ estimate or unverified

---

## 0. TL;DR

| Component | Verdict | MVP pick | Later |
|---|---|---|---|
| **STT** | Whistle (Cactus) is **not viable as the production STT now**. It has never seen Burmese script, and the only published new-language result is 30.5% WER on Portuguese. | **Meta Omnilingual ASR CTC-300M v2** (Apache-2.0, trained with Burmese), fine-tuned and run on CPU through sherpa-onnx | Distill into Whistle or a streaming Zipformer for on-device use |
| **TTS** | No small, commercially licensed Burmese TTS exists. You have to train one. | **Piper (VITS)** trained on a single-voice corpus that **VoxCPM2** generates (Apache-2.0, already speaks Burmese) or on 5–10 h of voice-actor recordings | **Pocket TTS** (CPU, streaming, cloning) fine-tuned on 100 h+, or **VoxCPM2** served on a GPU once there is revenue |
| **Pipeline** | Cascaded: VAD → STT → your LLM → TTS, streamed, with **Pipecat or LiveKit Agents** | Self-hosted on a Singapore CPU VPS | Fine-tune Smart Turn on Burmese |
| **Latency** | Realistic median is **~0.9–1.4 s** ⚠️. Getting under 1 s takes every trick in §5. | | |
| **Build cost** | **~$100–600** (§6) | | |
| **Hosting** | **~$20–30/mo for 100 users**. About $80–210/mo for 1,000 users, mostly the LLM API. | | |

This is how OpenAI and Meta do it, compared with your plan:
- **OpenAI GPT-Live and Meta Muse Realtime Voice** are speech-to-speech models: audio tokens go in and audio tokens come out, and they run full duplex. Muse reaches about 870 ms. 📄 https://research.meta.ai/blog/bringing-your-muse-to-life
- Building that for Burmese is out of reach on this budget.
- The cascaded pipeline is the standard DIY approach. It lands at roughly 0.8–1.5 s.

---

## 1. STT

### 1.1 Whistle findings (✅ verified locally in the `cactus` repo)
- **Size and license:** about 17 MB at 2-bit or 29 MB at 4-bit after fine-tuning. Apache-2.0. Encoder and decoder are 8 layers each at width 512.
- **Languages:** the base supports en, de, fr, es, it, nl and pl.
- **Fine-tuning:** `cactus whistle finetune` does LoRA on a frozen base. It can add new tokens and a new language tag.
- **Problems found for Burmese:**
  1. **The tokenizer has 0 Burmese pieces**, out of 8,192.
     - Byte fallback turns each Burmese character into 3 tokens.
     - With a cap of 320 tokens per clip, that leaves about 106 characters per clip. Longer clips are **silently skipped**.
     - Fix: pass `--tokens` with every Myanmar codepoint (U+1000–U+109F) plus the most common syllables, and keep clips at 15 s or less.
  2. **The evaluation metric is broken for Burmese.**
     - `whistle_finetune.py` `errors()` runs Whisper's `BasicTextNormalizer`, which replaces every Unicode mark (category M) with a space.
     - That strips the Burmese vowel signs and medials. For example, `မင်္ဂလာပါ ကျွန်တော်…` becomes `မင ဂလ ပ က န တ…`.
     - `by_character()` also leaves out MYANMAR, so it would compute WER on space-split phrases.
     - Fix: compute CER on NFC-normalized text and add `"MYANMAR"` to `by_character`.
  3. Training labels are not normalized, so **training itself is fine**. Only the score it reports is wrong.
- **Cactus's own warning** (✅ https://cactuscompute.com/blog/finetuning-whistle): "Scripts the base has never seen… need far more data before the text is usable." Their only new-language result is Brazilian Portuguese: about 10 h of FLEURS at `--lr 1e-2` went from 106.2% to **30.5% WER**.
- **Comparable results** (📄 https://arxiv.org/html/2609.09554, https://github.com/Hein-HtetSan/myanmar-asr): models far larger than Whistle, fine-tuned on Burmese, still reach only about 24–35% CER.
- **Estimate for Whistle with LoRA on 20–100 h:** 30–60% CER ⚠️. **That is not usable for an agent.** It's worth one cheap experiment (§4, step S4), but not as the plan.

### 1.2 Burmese STT landscape (CER, lower is better)

| Model | Params | Burmese CER | License | Notes |
|---|---|---|---|---|
| Whisper-large-v3, zero-shot | 1.55B | 123% | MIT | Returns empty output on most clips 📄 |
| Whisper-small, fine-tuned on ~10 h | 244M | ~53% | MIT | 📄 |
| Whisper-large-v3, fine-tuned on ~10 h (BuzzASR) | 1.55B | 24% | MIT | 📄 |
| SeamlessM4T v2, fine-tuned on 54 h | 2.3B | 13% | **NC** ❌ | |
| MMS-1B | 1B | ~20% | **NC** ❌ | |
| **Omnilingual CTC/LLM 1B** | ~1B | ~11% | **Apache-2.0** ✅ | 📄 BuzzASR Table 7 |
| **Omnilingual 7B** | 7B | 4.4–8.3% | **Apache-2.0** ✅ | Use as a **teacher / pseudo-labeler** |
| **Omnilingual CTC-300M v2** | 325M ✅ | not published (est. 12–20% ⚠️) | **Apache-2.0** ✅ | Runs in sherpa-onnx on CPU; input under 40 s; non-streaming |
| Parakeet, Canary, Moonshine, Kyutai STT | — | no Burmese | — | |

### 1.3 STT recommendation
1. **MVP:** Omnilingual CTC-300M v2.
   - Measure its zero-shot CER on the FLEURS `my_mm` test set first.
   - Then fine-tune it on FLEURS (CC-BY-4.0) + SLR80 (CC-BY-SA-4.0) + in-domain data.
   - Export to int8 ONNX for sherpa-onnx.
   - Run it per utterance after VAD, and re-run on the growing buffer to get partial results.
2. **Later, for on-device:**
   - Label licensed or self-recorded audio with Omnilingual 7B.
   - Use those labels to distill a 20–70M streaming Zipformer, or to retry Whistle with much more data.
3. **Text hygiene:**
   - Convert Zawgyi to Unicode: detect with `google/myanmar-tools`, convert with ICU `Zawgyi-my`.
   - Decide one policy for numerals (၁၂၃ vs 123) and one for English code-switching.
   - Always score with CER or syllable error rate, never WER.

### 1.4 STT data (commercial view)

| Source | Hours | License | Use? |
|---|---|---|---|
| FLEURS `my_mm` | ~12–16 h | CC-BY-4.0 | ✅ |
| OpenSLR SLR80 | ~4 h, female voices, read speech | CC-BY-SA-4.0 | ✅ (share-alike question for weights ⚠️) |
| `facebook/omnilingual-asr-corpus` | Burmese hours unchecked | CC-BY-4.0 | ✅ if Burmese is included |
| Common Voice `my` | ~0 validated | CC0 | — |
| Nexdata Burmese (212 h spontaneous, 120 h conversational) | 332 h | Paid commercial | 💰 Ask for a quote |
| NUG Myanmar ASR (366 h), WorldSpeech/RFA | — | Doubtful or NC; politically sensitive | ❌ |
| **YouTube scraping** | — | Breaks YouTube's ToS; copyright risk | ❌ for a commercial model |
| **Your own app audio** (opt-in consent) | grows over time | Yours | ✅ Best long-term in-domain data |

---

## 2. TTS

### 2.1 Landscape (filtered for commercial licenses)

| Model | Params | License (weights) | CPU real-time? | Streaming | Cloning | Burmese |
|---|---|---|---|---|---|---|
| **Piper (VITS)** | ~15–60M | Per voice (yours); engine is GPL-3.0, or the MIT legacy fork | ✅ | Sentence-level | ❌ | Must train; fine-tuning from any language works |
| **Kokoro-82M (StyleTTS2)** | 82M | Apache-2.0 | ✅ (RTF ~0.64 ⚠️) | Chunked | ❌ | Must train; no official recipe |
| **Pocket TTS (Kyutai)** | 100M | CC-BY-4.0 ✅ | ✅ (~200 ms to first chunk) | ✅ | ✅ | New-language config exists; needs 100 h or more |
| **VoxCPM2 (openbmb)** | 2B | **Apache-2.0** ✅ | ❌ (GPU with ~8 GB) | ✅ | ✅ plus voice design | **Supported** ✅; self-reported CER 1.42% |
| Qwen3-TTS, CosyVoice3, Chatterbox | 0.5–0.6B | Apache or MIT | GPU | ✅ | ✅ | No Burmese |
| MMS-TTS mya, F5-Myanmar-TTS, OmniVoice, XTTS-v2, OpenAudio | — | **NC** ❌ | | | | |

📄 Sources: https://huggingface.co/openbmb/VoxCPM2, https://huggingface.co/kyutai/pocket-tts, https://github.com/rhasspy/piper/blob/master/TRAINING.md

### 2.2 TTS recommendation
- **MVP (one natural voice): Piper VITS on CPU.**
  - **Data, option A (cheapest, ~$5): synthetic.** Use VoxCPM2 voice design to create one consistent Burmese voice, then synthesize 5–10 h of diverse, normalized Burmese text from it.
    - Licensing is clean: Apache-2.0, and the voice is designed rather than cloned from a real person.
    - **Gate:** native speakers must rate a 50-sentence sample before you train on it.
  - **Data, option B (best quality, ~$200–500 ⚠️):** record a voice actor for 5–10 h with a signed commercial release.
  - **Input:** Unicode characters, or phoneme IDs from Google's Burmese FST G2P (license unverified ⚠️). Run a quick A/B. Avoid espeak-ng `my`, which uses Vietnamese tones, and myG2P, which is NC.
  - **Text frontend:** expand numbers, dates and currency; handle English words; convert Zawgyi to Unicode.
- **Phase 2 (expressive, multiple voices, cloning):**
  - **Pocket TTS**, fine-tuned on 100 h or more. Sources: VoxCPM2 synthetic voices, Nexdata, your own recordings.
  - Or serve **VoxCPM2** directly once you can afford a GPU (≥$150–400/mo ⚠️).
  - Cloning needs consent checks; Pocket TTS's license prohibits non-consensual cloning.

---

## 3. Architecture (MVP)

```
Android / PWA ── WebRTC (Opus 16 kHz mono, 16–24 kbps, DTX+FEC, AEC/NS on)
               └─ fallback: TURN over TLS :443 (Myanmar DPI, UDP blocks)
        │
Singapore CPU VPS (e.g. Contabo VPS 8: 8 vCPU / 24 GB, ~$17–20/mo; SG was out of stock 3 Dec ⚠️)
  ├─ livekit-server (self-hosted, Apache-2.0)  [or Pipecat, BSD-2]
  └─ agent worker
       ├─ Silero VAD: early end-of-turn guess at ~200 ms, confirm at 250–400 ms
       ├─ STT: Omnilingual CTC-300M int8 (sherpa-onnx)
       ├─ LLM: your hosted API, Asia region, streaming, prompt caching,
       │       started speculatively on the early guess, cancelled if the user keeps talking
       ├─ TTS: Piper, sending clause by clause (split on ။ U+104B and ၊ U+104A)
       └─ barge-in: user speech while the bot talks → stop TTS and cancel the LLM
```
- **Avoid:** the TEN framework (license restrictions) and Vocode (inactive).
- **LiveKit's turn-detector model** is LiveKit-only and has no Burmese.
- **Smart Turn v3.2** (BSD-2) is open to fine-tuning, so it can be adapted to Burmese later.

---

## 4. Step-by-step plan (4 weeks)

**Week 1: measure before building (go/no-go gates)**
- S1. Build a data pipeline: download FLEURS `my_mm` and SLR80, convert Zawgyi to Unicode, resample to 16 kHz, split into ≤15 s clips, and write JSONL. Build a CER/syllable-error scorer.
- S2. Run Omnilingual CTC-300M v2 zero-shot on the FLEURS test set. Record CER and CPU latency on a VPS of the target size.
  - **Gate:** CER ≤25% zero-shot, or you plan to fine-tune.
- S3. Generate 50 VoxCPM2 Burmese sentences and have 3 native speakers rate them.
  - **Gate:** a mean opinion score (MOS) of 3.5 or higher means synthetic data (option A) is OK. Otherwise record a voice actor (option B).
- S4. *(optional, ~$5–20)* Whistle experiment: patch the metric, add the Myanmar tokens, about 20 h of data, lr 1e-2.
  - **Gate:** stop if CER is above 30%.
- S5. Prototype the pipeline on a hosted test voice to measure your LLM's TTFT in Burmese and its token cost (Burmese uses several times more tokens than English ⚠️).

**Week 2: train**
- S6. Fine-tune Omnilingual CTC-300M on FLEURS + SLR80 (+ any Nexdata purchase). Export int8 ONNX.
- S7. Generate or record 5–10 h of TTS data. Build the text normalizer. Train Piper, fine-tuning from an existing checkpoint.

**Week 3: integrate**
- S8. Set up the Pipecat or LiveKit agent: VAD, STT, LLM streaming, TTS chunking, barge-in, and TURN over 443.
- S9. Measure latency per stage at p50 and p95 from a Myanmar 4G phone. Tune endpointing, the speculative LLM call, and the size of the first TTS chunk.

**Week 4: harden**
- S10. Load-test concurrent sessions per vCPU and size the fleet.
- S11. Run a closed beta with about 20 Burmese users. Collect opt-in audio and corrections for the next STT round.
- S12. Privacy: don't store raw audio by default (see Myanmar Cybersecurity Law No. 1/2025 in §7).

---

## 5. Latency budget (user stops speaking → first audio)

| Stage | Target ⚠️ |
|---|---|
| Uplink (Myanmar 4G → Singapore) | 60–120 ms (measure it) |
| VAD endpointing | 250–400 ms (≈200 ms with a speculative LLM call) |
| STT final | 100–250 ms |
| LLM time to first token (Asia endpoint) | 250–500 ms |
| TTS first chunk (short first clause) | 100–200 ms |
| Downlink + playback | 60–120 ms |
| **Total** | **~0.9–1.4 s; under 1 s needs speculative LLM + streaming everything** |

---

## 6. Costs

### 6.1 Build (one-time)

| Item | Cost ⚠️ |
|---|---|
| Omnilingual CTC-300M fine-tune (4090 at ~$0.35–0.9/h, about 10–40 h) | $5–40 |
| Whistle experiment (optional) | $5–20 |
| VoxCPM2 synthetic corpus (10 h of audio at RTF 0.3 on a 4090) | <$5 |
| Piper training (1–3 days on a 4090) | $10–50 |
| *or* voice actor, 5–10 h, commercial release | $200–500 (Myanmar rates may be lower) |
| Nexdata commercial speech (optional) | quote needed |
| Native-speaker evaluation (MOS, CER spot checks) | $50–100 |
| **Total** | **~$100–600** |

Free alternative: Kaggle gives 2×T4 for about 30 GPU-h/week (the P100 was retired Sep 2026). Colab's free T4 has unpublished limits.

### 6.2 Hosting (monthly)

| | 100 users × 10 min/day | 1,000 users × 10 min/day |
|---|---|---|
| CPU VPS (Singapore) | ~$17–20 | ~$40–100 (benchmark first) |
| LiveKit/TURN self-hosted | $0 | $0 |
| LLM API (flash-lite class, caching) | ~$4–11 | ~$40–110 |
| **Total** | **~$20–30 ✅** | **~$80–210 ❌ over the $50 cap** |

Ruled out for real-time:
- Serverless GPU: 1–2 s cold starts.
- An always-warm GPU: ~$390–540/mo.
- Oracle's free tier: now 2 cores / 12 GB.
- Hetzner Singapore: prices up 51–95% (Jun 2026).

### 6.3 Reference: hosted APIs (not used, own-models constraint)

| Service | Price |
|---|---|
| STT: Google Chirp 3 my-MM | $0.96/h |
| STT: Azure my-MM | $1/h real-time |
| STT: ElevenLabs Scribe | ~$0.2–0.4/h |
| TTS: Azure my-MM Nilar/Thiha | ~$15–16 per 1M characters ⚠️ |
| TTS: Gemini TTS my-MM (preview) | ~$0.90 per hour of audio ⚠️ |
| TTS: ElevenLabs | ~$50–100 per 1M characters ⚠️ |

At 1,000 users, about 2,500 h a month of user speech means hosted STT alone would cost about $450–2,500/mo. Self-hosting wins on cost, and hosted APIs win on time to market.

---

## 7. Risks and legal

| Risk | Mitigation |
|---|---|
| Omnilingual 300M Burmese CER unknown | Gate S2; fall back to 1B on a bigger CPU, or fine-tune more |
| VoxCPM2 Burmese naturalness unknown (self-reported CER only) | Gate S3; voice actor as fallback |
| CPU capacity per session unknown | Benchmark in S10 before sizing |
| No Burmese turn detector → slow endpointing | Speculative LLM call; later fine-tune Smart Turn |
| SLR80 share-alike may reach model weights | Get legal advice ⚠️, or exclude SLR80 from production weights |
| Piper engine is GPL-3.0 | Running it on a server isn't distribution. On-device use needs the MIT fork or GPL compliance |
| Myanmar Cybersecurity Law 1/2025 (registration and data retention above 100k users); 95+ internet shutdowns in 2025; VPN blocking with deep packet inspection | Minimize stored data; TURN/TLS on 443 fallback; text-mode fallback |
| Mytel is under US sanctions; payments in Myanmar | Check sanctions and payment rails before monetizing |
| YouTube-scraped or NC datasets | Exclude from commercial weights |

---

## 8. Patches needed in the `cactus` repo (only if you pursue Whistle)
- `cactus/model/whistle_finetune.py` `by_character()`: add `"MYANMAR"`.
- `errors()`: for Burmese, skip `BasicTextNormalizer` (it removes category-M marks). Instead use NFC, strip punctuation, and compute character-level edit distance.
- Generate `tokens.txt` with the Myanmar codepoints U+1000–U+109F (and optionally the top-N syllables from the training text).
