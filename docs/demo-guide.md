# Demo guide

## Before the evaluators arrive
```
cd ~/Projects/rop-screening
.venv/bin/python -m demo.app
```
Open http://127.0.0.1:8000. No internet is needed. Click one photo to warm it up.
If port 8000 is taken, add `--port 8010`.

## Five-minute walkthrough

1. **Let them go first (1 min).** Pick a photo and ask an evaluator what they see. Then read
   the model's answer and press "Show the specialist's label". The photos are drawn at random
   from babies the model never trained on; press "Draw 8 more at random" to prove it.
2. **Show where it looked (1 min).** Slide the heatmap up. For stage 1-2 it should sit on the
   pale ridge line. Click another stage to see what little points to that one.
3. **Try to fool it (1 min).** Hand over the mouse. Rotate and darken: the answer usually
   holds. Push blur past about 2: it often refuses to answer, which is what it should do.
   Then upload something that isn't a retina, and it refuses that too.
4. **Show it failing (1 min).** Switch to "Hospital in India" and press "Draw 8 more at
   random" once. Of the four ROP photos there, two are called ROP, one is called normal but
   marked unsure, and one is simply missed (74% normal). Say so before they notice.
5. **Close on "How well it works" (1 min).**

## Numbers to know

Averages over three image-only models, from `docs/results.md`.

| | Shenzhen test (156 photos, 68 babies) | India (163 photos) |
|---|---|---|
| Right stage | 94% | not recorded in this set |
| ROP photos caught | 97% | 72% |
| Normal photos cleared | 100% | 94% |

The demo model (`image_s44`, chosen on validation score) under the sliders, on the test photos:

| Change | Right stage | Refused |
|---|---|---|
| None | 95% | 0% |
| Rotated 90° | 83% | 1% |
| Brightness 60% | 93% | 0% |
| Brightness 140% | 89% | 8% |
| Blur 2 px | 87% | 51% |
| Blur 4 px | 54% | 84% |

"Right stage" counts every photo, including those the demo would refuse. The input check
refused all 60 ordinary pictures tried, and none of the Shenzhen test or Indian photos.

## Likely questions

- **97% sounds too good.** It is one hospital's selected photos. On another hospital's photos
  it drops to 72%. No baby is in both training and test, no near-duplicates were found
  between them, and shuffled labels score at chance, so it isn't a leak.
- **Why does it drop in India?** Different cameras, lighting and patients. The usual remedy is
  training photos from more hospitals. We have not tested that.
- **Did birth details help?** Not measurably: macro-F1 0.941 with them, 0.936 without, which
  is inside the variation between runs.
- **Which stages get confused?** Mostly stage 1-2 with stage 3, which are neighbours.
- **Is the heatmap proof?** No. It is a coarse 12 by 12 map of what raised the score.
- **Could a doctor use it today?** No. It doesn't judge zone or plus disease, which decide
  treatment, and it has had no clinical validation.
- **What if I upload an adult's retinal photo?** We haven't tested that. The model only knows
  infant photos, so its answer shouldn't be trusted.
- **What's next?** Similar-case search, the infant timeline, and more hospitals' photos.
