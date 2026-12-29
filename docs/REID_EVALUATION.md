# Re-identification and mapping evaluation

Measured on a labelled WILDTRACK sample: 4 synchronized cameras, 80 frames each at 2 fps (40 s), outdoors and crowded. **This is not the project's own site.** Treat the thresholds as better-founded starting points and repeat the measurement on labelled site footage.

## Similarity scores (OSNet AIN x1.0 MSMT17)

894 clear crops of 84 people.

| Pair | Median | 5th-95th percentile | Scoring >= .80 |
|---|---|---|---|
| Same person, same camera, 1 s apart | .84 | .68-.93 | 72.9% |
| Same person, same camera, more than 10 s apart | .76 | .59-.85 | 24.3% |
| **Same person, different camera** | **.63** | .48-.78 | **2.3%** |
| Different people, same camera | .48 | .37-.62 | 0.0% |
| Different people, different camera | .44 | .35-.55 | 0.0% |

The previous .80 cross-camera threshold gave no answer in 99.5% of single-reference attempts, although the highest-scoring person was correct in 83.4% (one reference) to 93.2% (five references).

Thresholds were chosen on half of the people and checked on the other half (three consecutive samples, .08 margin, appearance only):

| Threshold | References | Correct when they fire: tuning / held-out |
|---|---|---|
| .65 (suggest) | 1 | 90.9% / 92.6% |
| .70 (confirm, plus timing, calibration and position gates) | 5 | 97.6% / 100% |
| .60 | 1 | 86.8% / 75.0% (rejected) |

## Selected-person playback, before and after

32 people replayed through `PlaybackController`. Labelled boxes stood in for local tracks, with a new local ID after each occlusion, so this isolates identity, handoff and mapping from detector quality. The earlier code was given a corrected sampling interval, because its original one barely sampled 2 fps video.

| Scenario | Followed when visible | In other cameras | Wrong-person frames |
|---|---|---|---|
| One click: before / after | 13.8% / 17.2% | 0% / 0% | 0 / 0 |
| Operator confirms once per camera: before / after | 33.1% / 56.4% | 20.2% / 52.6% | 1 / 1 |
| Five references and verified timing: before / after | 16.6% / 22.9% | 0% / 8.9% | 0 / 0 |

With its original interval, the earlier code followed 17.2% in the one-click scenario, the same as now. The one-click gain is in suggestions: 212 correct and 18 wrong, against 4 and 0 before. After an operator has already confirmed the visible cameras, the remaining suggestions are much less reliable (38 correct, 28 wrong), because the person is often absent. Suggestions always need a visual check.

These before/after figures were measured before confirmed matches were added to the gallery. That later change was measured separately: when the operator confirmed the person in just one other camera, correct suggestions rose from 147 to 172 and wrong ones stayed at 25. The share of time the person was followed did not change (30.3%). With one confirmation in every camera, it rose from 56.4% to 57.4%.

Map error was .11-.12 m median and .19-.22 m at the 95th percentile. This is a best case: labelled boxes have accurate feet and the dataset calibration is precise.

## Detector and tracker

- YOLO11n at 640 px found 51-74% of labelled people at confidence .10. Only 7-49% reached BoxMOT's default .62 track-start confidence; the adapter now uses .25. At 1280 px, detection rose to 63-81%.
- On a 4-core CPU, playback took roughly .3-.5 s per frame per camera with about six people. In crowded frames nearly all of that was OSNet, which BoT-SORT runs on every detection.

## Sample calibration

Validation error is at most .21 m. Coverage is only 19-38% of each image, so people elsewhere are tracked but not mapped. Camera 1's validation points all lie outside its calibration points' hull, and leaving one point out moves cameras 1 and 2 by up to .44 m: they would benefit from more, better-spread points.

## Remaining limitations, most important first

1. One reference view is weak across cameras. Five references raised correct top matches from 83.4% to 93.2%, so an operator needs to confirm several clear, different views before matching is at its best.
2. Automatic handoff needs start and end skew of at most 50 ms. The project's recordings have no such measurement, so handoff there stays manual.
3. Only one person can be followed at a time, and identities do not persist between runs.
4. A same-camera return is automatic only within three seconds.
5. Camera topology and walking times are not used in matching.
6. Feet are taken as the bottom of the box. Occluded feet and lens distortion are not corrected.
7. No labelled footage from the real site exists yet.
