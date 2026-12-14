# Field notes

Lessons from running these checks on real short-video production.
Each one cost a re-render to learn.

## Audio energy is not lip-sync

A clip can have perfectly loud narration over a presenter whose mouth
never opens. RMS/energy checks pass; viewers instantly see it.
Measure the mouth (this tool's `mouth` command) and verify every
placed sentence against the timeline: no sentence over `closed` or
`noface` samples.

## Verify numbers with a bigger Whisper model

`tiny` misheard "8000" as "8.5" and "32" as "3.2" in product narration.
Word-level similarity still looked acceptable — the *numbers* were
wrong. Transcribe with `base` or larger, and gate on the missing-number
list, not the overall similarity score.

## Face similarity is lighting-sensitive

Same person, bright frontal frame: 0.76–0.82. Same person, warm night
scene: 0.3–0.6. A low score in a night shot does not prove a face swap,
and a passing score does not prove identity. Use the number to decide
where to look, then look.

## Subtitle windows must not share an exact endpoint

ffmpeg `drawtext between(t,a,b)` is inclusive at both ends. If sentence
1 ends at X and sentence 2 starts at X, exactly one frame draws both,
garbled. End every window at `boundary - 0.02`, and verify by frame
number (`select='eq(n,N)'`), not by `-ss` seeks.

## Chroma-key: measure alpha inside the product, not the whole frame

Keying a green-screen product GIF: `colorkey` produced 87.7%
transparent pixels (looked fine) while the product body itself was
only 45% opaque — dark and speckled on composite. `chromakey` with a
tighter similarity gave body alpha 1.00. Always measure mean alpha
inside the subject's bounding box. And key in one filter chain from
the source; routing the keyed layer through an intermediate H.264
encode drops the alpha channel entirely.

## The honest ceiling without a GPU

Phoneme-level lip-sync and large video models need a GPU. On CPU you
can still get sentence-level alignment verified by measurement —
which catches the failures viewers actually notice. Don't fake the
rest; say where the ceiling is.
