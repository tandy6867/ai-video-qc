# ai-video-qc

**Objective, CPU-only quality checks for AI-generated talking-head videos.**
No GPU, no paid APIs. Built from the checks we run before publishing short
product videos, where the generator's favourite silent failures are:

1. **The mouth doesn't move while narration plays** — audio energy looks
   fine, the presenter's lips never open.
2. **The narration says the wrong words** — especially numbers
   ("8000 mAh" heard back as "8.5").
3. **The presenter becomes a different person between shots.**

`ai-video-qc` measures all three so you can gate a render pipeline or a
manual review on numbers instead of vibes.

## Install

```bash
pip install "ai-video-qc[all]"   # or [mouth] / [transcribe] / [face]
```

From source:

```bash
git clone <this-repo> && cd ai-video-qc
pip install -e ".[all]"
```

> Note: `faster-whisper` currently breaks with `av>=19`
> (`metadata_errors`). If transcription fails to import, pin `av==14.0.0`.

## Usage

### 1. Mouth-openness timeline (lip-sync check)

```bash
ai-video-qc mouth clip.mp4 --start 0 --end 10 --fps 5
#   0.00 open=0.214 open
#   0.20 open=0.331 open
#   ...
#  11.00 open=0.007 closed      <- narration must not play here
```

Openness = inner-lip gap / mouth width (MediaPipe FaceLandmarker,
landmarks 13/14 vs 61/291), so thresholds are scale-invariant:
`> 0.15` clearly open, `< 0.05` closed. Add `--json` for machine
readable output, `--fail-on-closed` to exit non-zero in CI.
The 3.6 MB FaceLandmarker model downloads once to your cache dir
(override with `--model` or `$AI_VIDEO_QC_FACE_LANDMARKER`).

### 2. Narration word check

```bash
ai-video-qc transcribe clip.mp4 --language id \
  --expect "Baterai 8000 mAh, berat hanya 32 gram"
```

Prints the transcript, a similarity score against your script, and any
**missing numbers** — the mistakes that actually cost money. Use
`--model-size base` or larger when numbers matter; `tiny` mishears them.

### 3. Same-person check across shots

```bash
ai-video-qc face shot1.mp4 2.0 shot2.mp4 1.5
# {"similarity": 0.822, "verdict": "same"}
```

InsightFace (`buffalo_l`) embeddings, cosine similarity:
`> 0.7` same person, `< 0.6` likely different, in between check
visually — warm night lighting and profile angles depress the score
even for the same person. Only run this on faces you generated or have
rights to process; it is a consistency check, not identification.

### 4. Subtitle boundary check

```bash
ai-video-qc subtitles captions.srt --fix captions.fixed.srt
```

ffmpeg `drawtext between(t,a,b)` includes both endpoints, so a cue
ending exactly when the next starts double-draws the boundary frame —
both sentences garbled on one frame. This flags shared endpoints,
overlaps and bad durations, and `--fix` writes a copy with touching
cue ends pulled back 0.02 s.

### 5. Chroma-key alpha check

```bash
ai-video-qc chroma keyed-product.png
# {"bbox": [...], "mean_alpha": 1.0, "verdict": "clean"}
```

Measures mean alpha **inside the subject's bounding box**, not the
whole frame: a bad key can show 87.7% transparent pixels while the
product body sits at alpha 0.45, dark and speckled. `>= 0.95` clean,
`< 0.80` the key is eating the subject.

### 6. Combined report

```bash
ai-video-qc report clip.mp4 --language zh --expect "你的台词…" > qc.json
```

## Field notes

Hard-won details from production use live in
[docs/field-notes.md](docs/field-notes.md): subtitle boundary frames,
chroma-key alpha measurement, and why sentence-level alignment is the
honest ceiling without a GPU.

## Limitations

- Sentence-level lip-sync verification, not phoneme-level sync
  (that needs LatentSync/MuseTalk-class models and a GPU).
- Face scores are lighting/angle sensitive; treat 0.6–0.7 as "look".
- Whisper will still mishear rare words; the number check is the gate,
  the similarity score is a hint.

## License

MIT. Model weights belong to their respective projects (MediaPipe,
Whisper, InsightFace) and download from their official sources.

---

## 中文说明

`ai-video-qc` 是给 AI 生成的口播/带货短视频用的**客观质检工具**，
纯 CPU、无需 GPU、不花钱。发布前查三件最容易翻车的事：

1. **口型**：旁白在播、主播嘴没动（`mouth` 子命令，逐帧测嘴唇开合度）；
2. **台词**：配音说错词、尤其说错数字（`transcribe`，转写后和剧本比对，
   单独报缺失的数字）；
3. **换脸**：分段生成时主播换了个人（`face`，跨镜头人脸相似度，
   >0.7 同人、<0.6 大概率换人、中间靠肉眼）；
4. **字幕边界**：相邻两句首尾相接会在交界帧叠字（`subtitles`，
   可自动修复）；
5. **绿幕抠像**：整帧透明率看着对、产品内部却被吃掉（`chroma`，
   测主体框内平均 alpha）。

安装：`pip install "ai-video-qc[all]"`；用法见上方英文示例。
经验教训（字幕边界帧、绿幕抠像要测产品内部 alpha 等）见
`docs/field-notes.md`。
