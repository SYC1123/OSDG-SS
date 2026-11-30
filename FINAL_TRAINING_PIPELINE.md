# Final GTAV training pipeline

The release pipeline has two training stages and one reporting step.

1. Representation warmup runs for 20 epochs with source supervision, PW-PCL at weight 0.1,
   and the configured ISW schedule. Each epoch writes training progress and a
   resumable checkpoint. No calibration or target inference runs here.
2. Regularization starts from the warmup checkpoint and runs two epochs with
   the final GTAV settings. The final preset uses PW-PCL weight 0.2, OSReg
   weight 0.01, nearest-Euclidean OSReg mining, Gaussian sigma 1, queue size
   1000, five candidates per seed, and a 0.3 rejection screen. Each epoch
   writes training progress and a resumable checkpoint. No calibration or
   target inference runs during these epochs.
3. After regularization epoch 2, `tools/calibrate.py` runs once on the source calibration
   manifest. `tools/evaluate.py` then runs once per target manifest using the
   calibrated PCRS threshold. The final output contains the threshold,
   Common, Private, H, and Known-to-Unknown metrics.

The standard command is:

```bash
python -u run.py --source gtav --gpu 1 --data-root /path/to/dataset/parent
```

`run_full_experiment.py` provides the same two stages and final reporting for
an explicit output directory. The resolved configuration is saved with the
run. During training, a representative log line is:

```text
epoch=2 micro_batch=35/2064 accumulation=5/5 optimizer_step=420 \
loss=0.29639 CE=0.13186 PCL=0.35833 OSReg=1.25826 ISW=0.00000 \
lr=0.00977309 synthesis={'mask_features': 45, 'seeds': 42,
'candidates': 210, 'retained': 207, 'queued': 11533,
'retained_score_mean': 0.08575}
```

After the final checkpoint, the only reporting lines are calibration and final
target metrics:

```text
Calibration complete: threshold=...
Threshold ... Common=... Private=... H=... Known→Unknown=...%
```
