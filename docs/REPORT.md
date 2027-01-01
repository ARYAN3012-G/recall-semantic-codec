# Recall: technical report

Team Astra, IIITDM Kurnool. SIC GenAI Hackathon, Problem 3: Semantic Media Codec.

## 1. Problem and motivation

A recorded lecture carries its meaning in slides, speech, timing and the speaker's behaviour. Recall stores those parts explicitly and lets a
decoder rebuild a continuous video. We ask: *can semantic-weighted, reconstruction-guided allocation of motion samples preserve speaker behaviour
better than uniform or reconstruction-only sampling at the same package size?*

Scope: 60 to 90 second lectures with a fixed layout, static slides and one mostly front-facing speaker.

## 2. Related approaches

Standard codecs (H.264, AV1) remove repeated pixels and work on any video. Talking-head codecs send keypoints and synthesise the face. Recall
combines lossless slides and real speech with keypoint-based face synthesis, and adds an allocation loop driven by lecture meaning.

## 3. Semantic representation

A `.recall` file is a ZIP archive, so every part can be inspected.

| File | Content |
|---|---|
| `manifest.json` | Layout, slide timeline, transcript with word start times, asset references |
| `slides/*.webp` | First slide complete, later slides as changed regions; lossless by default |
| `speech.opus` | Original voice, 16 kbps |
| `ref.webp` | One image of the speaker |
| `motion.bin` | Mouth: 6 values for every frame. Head pose and other expression: 18 bytes per stored sample |

**Kept:** slides, speech, timing, identity, mouth motion, selected head motion. **Dropped:** repeated frames, sensor noise, hands, background changes.

## 4. Encoder

1. Detect slide states with the speaker box masked. Each state is the median of settled frames.
2. Transcribe with faster-whisper (small.en).
3. Extract face motion with LivePortrait: pose, scale, translation and 21 expression keypoints.
4. Score importance per frame from slide changes, key words, numbers, negations, vocal emphasis and pauses.
5. Store slides, speech and mouth motion first. If they exceed the budget, report the minimum size and stop.
6. Spend the rest on motion samples. For each gap between samples, try single samples and small groups, then take the largest drop in weighted error per byte.

The preview used in step 6 interpolates motion and compares keypoints. It does not render pixels, which keeps the loop under one second.
An early version tried only single samples and stalled on long gaps where one sample does not help; testing small groups fixed it.

**Change from the proposal:** mouth motion is stored for every frame, because sparse mouth samples cannot follow speech. Allocation covers head pose and the other expressions.

## 5. Decoder

The decoder opens only the package and shared pretrained models. It rebuilds the slide timeline, animates the reference image frame by frame,
blends it into the speaker box and adds the speech. We confirmed this by decoding in a folder that held only the package.
If rendering fails, it shows the still image and counts those frames; this did not happen in any test.

## 6. Experimental setup

Five excerpts from FOSDEM 2021 talks with five speakers. Two clips (git tooling, docusaurus) were used for tuning; three were held out.
Parameters were fixed before the held-out clips were run. Hardware: RTX 4070 Laptop GPU (8 GB), Core i7-13700H. AV1 is libaom with cpu-used 6;
H.264 is x264 preset slow. All systems use the same 16 kbps Opus speech.

## 7. Results

### Allocation at equal size

Motion error at important moments (most important quarter of frames). Lower is better.

| Clip | Samples | Uniform | Reconstruction-only | Semantic |
|---|---|---|---|---|
| Query optimization | 29 | 0.377 | 0.241 | 0.228 |
| Query optimization | 57 | 0.211 | 0.118 | 0.122 |
| Query optimization | 113 | 0.059 | 0.047 | 0.033 |
| Query optimization | 224 | 0.024 | 0.018 | 0.015 |
| Theatre registers | 29 | 0.396 | 0.203 | 0.098 |
| Theatre registers | 57 | 0.152 | 0.109 | 0.096 |
| Theatre registers | 113 | 0.065 | 0.046 | 0.032 |
| Theatre registers | 224 | 0.035 | 0.020 | 0.017 |
| Oracle migration | 29 | 0.779 | 0.531 | 0.433 |
| Oracle migration | 57 | 0.396 | 0.301 | 0.225 |
| Oracle migration | 113 | 0.115 | 0.092 | 0.079 |
| Oracle migration | 224 | 0.049 | 0.035 | 0.032 |

Semantic allocation is lowest in 11 of 12 cases. This measures the goal the loop optimises, so it shows that the loop works; it does not show that viewers notice.

Head-pose error at important moments, measured again from rendered frames (degrees, 57 samples):

| Clip | Uniform | Reconstruction-only | Semantic |
|---|---|---|---|
| Query optimization | 1.39 | 1.12 | 1.12 |
| Theatre registers | 1.09 | 1.07 | 1.05 |
| Oracle migration | 2.23 | 1.90 | 1.76 |

After rendering, semantic beats uniform on all three clips. Against reconstruction-only it is level on one clip and ahead on two.

### Against standard codecs

| Clip | System | KB | Slide SSIM | Identity | Lip match | Lip lag (ms) | Pose error (deg) | Jitter vs original | Repeated frames (s) |
|---|---|---|---|---|---|---|---|---|---|
| Query optimization | recall lossless slides | 461 | 0.999 | 0.90 | 0.96 | 0 | 1.14 | 0.41 | 0.00 |
| Query optimization | recall compact slides (q90) | 380 | 0.999 | 0.90 | 0.96 | 0 | 1.14 | 0.41 | 0.00 |
| Query optimization | h264 crf 26 | 781 | 0.999 | 0.94 | 0.94 | 0 | 0.42 | 0.94 | 0.00 |
| Query optimization | h264 crf 35 | 459 | 0.997 | 0.77 | 0.80 | 0 | 0.64 | 1.13 | 0.00 |
| Query optimization | av1 crf 40 | 562 | 0.999 | 0.90 | 0.90 | 0 | 0.53 | 0.77 | 0.00 |
| Query optimization | av1 crf 52 | 427 | 0.999 | 0.81 | 0.81 | 0 | 0.72 | 0.79 | 0.00 |
| Query optimization | av1 crf 63 | 325 | 0.996 | 0.57 | 0.47 | 0 | 1.27 | 0.80 | 0.00 |
| Theatre registers | recall lossless slides | 1,311 | 0.997 | 0.88 | 0.96 | 0 | 1.06 | 0.30 | 0.00 |
| Theatre registers | recall compact slides (q90) | 596 | 0.995 | 0.88 | 0.96 | 0 | 1.06 | 0.30 | 0.00 |
| Theatre registers | h264 crf 26 | 1,159 | 0.995 | 0.95 | 0.98 | 0 | 0.28 | 0.95 | 0.00 |
| Theatre registers | h264 crf 35 | 639 | 0.982 | 0.79 | 0.90 | 0 | 0.57 | 0.97 | 0.12 |
| Theatre registers | av1 crf 40 | 677 | 0.994 | 0.92 | 0.95 | 0 | 0.41 | 0.93 | 0.76 |
| Theatre registers | av1 crf 52 | 486 | 0.987 | 0.84 | 0.84 | 0 | 0.68 | 0.88 | 3.00 |
| Theatre registers | av1 crf 63 | 324 | 0.957 | 0.50 | 0.34 | 80 | 1.60 | 0.80 | 0.76 |
| Oracle migration | recall lossless slides | 508 | 0.999 | 0.83 | 0.94 | 0 | 2.29 | 0.39 | 0.04 |
| Oracle migration | recall compact slides (q90) | 333 | 0.998 | 0.83 | 0.94 | 0 | 2.29 | 0.39 | 0.04 |
| Oracle migration | h264 crf 26 | 1,057 | 0.998 | 0.91 | 0.95 | 0 | 0.65 | 1.06 | 0.12 |
| Oracle migration | h264 crf 35 | 632 | 0.992 | 0.68 | 0.80 | 0 | 1.27 | 1.22 | 0.12 |
| Oracle migration | av1 crf 40 | 550 | 0.999 | 0.88 | 0.88 | 0 | 0.77 | 1.01 | 0.16 |
| Oracle migration | av1 crf 52 | 414 | 0.998 | 0.74 | 0.74 | 0 | 1.18 | 1.10 | 0.00 |
| Oracle migration | av1 crf 63 | 309 | 0.992 | 0.37 | 0.29 | -40 | 2.95 | 1.11 | 0.24 |

- Near AV1's file size, Recall gives a better lip match on all three clips, and better identity on two.
- On the theatre clip, AV1 at 677 KB has better identity than Recall at 596 KB.
- AV1 and H.264 usually track head pose more exactly. Recall also smooths small head movements (jitter below 1).
- With lossless slides, Recall is larger than AV1 on photo-heavy slides (1,311 KB on the theatre clip).

### Compute and speech

| Clip | Length (s) | Encode (s) | Decode (s) | Decode / length | Peak GPU (GB) | Minimum size (KB) | Word difference after speech coding |
|---|---|---|---|---|---|---|---|
| Query optimization | 67.9 | 39 | 171 | 2.5x | 4.3 | 460 | 3.0% |
| Theatre registers | 68.8 | 42 | 170 | 2.5x | 4.3 | 1,310 | 8.8% |
| Oracle migration | 68.0 | 36 | 176 | 2.6x | 4.3 | 507 | 0.7% |

The last column compares automatic transcripts before and after speech coding. It is not an error rate against a human transcript.

## 8. Limitations

- Lip and pose scores use LivePortrait's own extractor, which also drives our renderer, so they may favour Recall. Identity uses a separate model, SFace.
- There is no human evaluation yet, and only three test clips.
- The speaker box is suggested automatically from the face and the straight borders around it. On the five clips used to build this step it overlaps the true box by 99% or more.
  On six new FOSDEM talks, checked by eye, five were right and one was slightly short at the top, so the user should check it. Hands, moving cameras and embedded videos are not reproduced.
- The rebuilt face has a slight pink tint. Decoding is slower than real time. Model weights are not counted in package size.

## 9. Future work

Faster decoding, more layouts, a neural speech codec, more speakers and a blind human study.

## 10. Conclusion

For fixed-layout lectures, Recall rebuilds a continuous video from a package of a few hundred kilobytes, and keeps the face clearer than AV1 at similar
sizes in most of our tests. Weighting by meaning reliably moves accuracy to important moments; the gain over reconstruction-only allocation is modest.
