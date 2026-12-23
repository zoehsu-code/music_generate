# OSSL-v2 | Scene cuts and music events (E1–E6)

Independent analysis of V2M-Zero Fig. 1(b). Dataset, aggregation and lag
sampling for that figure are unconfirmed. Do not treat the published 0.6
as a pass threshold. No model weights or GPU required.

## Lighthouse

Run from the repository root on a login node with Python module and pip access.

```bash
cd /home/xvming/OSSL_Event_Alignment/music_generate
git pull --ff-only origin main
bash experiments/scene_cuts/submit.sh pilot
# After inspecting pilot coverage and controls:
bash experiments/scene_cuts/submit.sh full
```

The wrapper installs CPU dependencies in a separate scratch venv, runs unit
tests including a known-cut video, and submits a scan array plus an afterok
summary. Pilot samples 50 **train** targets with seed 20261223. Full uses
64 shards (at most 8 concurrent). Both use the entire eligible train donor pool.
The full run includes pilot targets. Use held-out films for confirmation.
Use `squeue -u "$USER"` and inspect the printed output path and logs.
To resume after jobs stop, append the same run ID printed at submission.
Completed clip files are atomic. A changed code/config requires a new ID.
Use a fresh ID if inputs or dependencies change. Do not edit the checkout
or caches while a job is queued or running.

Default CUT_ROOT: /scratch/aimusic_project_root/xvming/OSSL_Event_Alignment.
Override paths by exporting variables before submitting.

| Variable | Default under CUT_ROOT | Required inputs |
| --- | --- | --- |
| OSSL_ROOT | data/OSSL-v2 | splits/train.txt and train/video/MOVIE/CLIP.mp4 |
| VIDEO_ROOT | event_curves | train/MOVIE/CLIP/metadata.json and CLIP_{raw_event_curve,native_timestamps,frame_timestamps}.npy |
| MUSIC_RESULT_ROOT | music_event_curves/msd_l7_wav_run01 | train/MOVIE/CLIP/{metadata.json,music_raw.npz} |
| CUT_ENV | envs/scene-cuts-py312-v1 | created by submit.sh |

Use separated WAV caches. The existing MusicFM failure list is excluded
before sampling. Missing files, malformed timestamps or decoder frame count
disagreements fail the shard with a traceback. Inspect the logs before retry.
Duration gaps over 100 ms, short common support (<5.08 s) and constant
full curves are flagged and excluded. Assumes coincident clip starts.
Cuts are PySceneDetect AdaptiveDetector defaults mapped to saved frame PTS.
The first frame is never a cut.

## Read the results

Under CUT_ROOT/analysis/scene_cuts/MODE_ID inspect coverage.json and clips.csv
first (seconds, donors, exclusions). summary.csv contains point estimates,
95% pointwise film bootstrap intervals (2,000 draws), eligible films and clips.
overview.png shows the lag sweep, event-triggered means and heatmaps.
config.json, packages.txt, git_revision.txt and clips/MOVIE/*.json.gz preserve
settings and per-clip statistics [signed mean, mean magnitude, valid count].
Counts include repeated control draws and are not independent sample sizes.

| Experiment | Summary metric | Meaning |
| --- | --- | --- |
| E1 | full, window/1/31/cut | Full clip and one-second cut-centered Pearson r |
| E2 | window/1/31/{random,noncut,cut_minus_random,cut_minus_noncut} | Uniform anchors and buffered non-cut controls within the same clip |
| E3 | shift/*, lag/*, within/*, cross/* | Same-track timing and pairing controls |
| E4 | eta/LAG/{cut,random,delta} | Smoothed standardized music change around cuts vs random anchors |
| E5 | window/WIDTH/KERNEL/* | Five durations by five smoothing kernels |
| E6 | mask/RADIUS/{full,noncut,random,delta} | Correlation after removing cut neighborhoods vs equal-size random masks |

Primary exploratory contrast: window/1/31/cut_minus_random, signed mean.
Use paired contrasts, not subtraction of marginal means with different
coverage. Within clips, average finite windows/control draws. Then average
clips within each film and give films equal weight. Absolute contrasts
are differences of magnitudes. Single-film intervals are blank. Flat
windows are undefined. No-cut clips contribute to full only. E4 values
are music amplitudes in standardized units, not correlations. Bands do
not correct for the exploratory grid or dependence via reused donors.

- Standardize per clip before interpolation to common 25 Hz support.
  Hann lengths 1 (off), 9, 19, 31, 61 samples with edge padding. Widths
  0.5, 1, 2, 4, 8 seconds use symmetric grid points within half-width.
  Each cut rounds to the nearest grid sample. E2 excludes cuts plus 30
  samples of padding for non-cut windows across the E5 sweep.
- Ten random draws per anchor. Shift controls are uniform signed offsets
  of 13–50 samples on fixed support. Lag labels are samples divided by
  25 to obtain seconds. Positive means music later. E4 spans ±2 s.
- One random non-overlapping donor from the same film if available and
  one from another film (uniform film then clip). Sample equal-length
  windows inside donors. These exploratory controls do not match genre,
  event density or whole-clip duration. Donor IDs are recorded.
- E6 uses unsmoothed grid signals to avoid Hann leakage. Remove ±0.25,
  0.5, 1 or 2 seconds and retain at least two seconds total. Shift only
  the boolean mask circularly for the random control. Encoder context may
  still span cuts. E6 measures remaining correlation, not conditional
  predictive value, causal effects or listener preference.
