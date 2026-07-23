# Angle-Aware Crystal Property Predictor (ALIGNN-style rewrite)

Rewrite of the CrysXPP-based pipeline to reach CGCNN/ALIGNN-level formation-energy
MAE at ~29k training crystals. Key changes vs. the old code:

| Area | Old | New |
|---|---|---|
| Angle usage | one-way, static angle patch | full ALIGNN blocks: angles, bonds, atoms all updated every layer |
| Optimizer | SGD, single LR drop at epoch 100 | AdamW + 5-epoch warmup + cosine annealing over all 300 epochs |
| Loss | MSE (wrong metric) | L1 (directly optimizes MAE) |
| Padded neighbors | leaked atom-0 features | explicit mask, contribute exactly zero |
| Model selection | on the **test** set (leakage) | on a proper validation split; test evaluated once at the end |
| Eval weights | raw | EMA (decay 0.999) |
| Precision | fp32 | mixed precision (fast on A6000) |
| Data loading | pymatgen + Python loops every epoch | vectorized, cached to disk once |
| Resume | partial | full (model/EMA/optimizer/scheduler/scaler/normalizer), atomic saves, `--resume auto` |

## Files
- `model.py`     — ALIGNN-style network (class name kept as `CrystalGraphConvNet`)
- `data_prop.py` — dataset with neighbor mask, vectorized line graph, disk cache
- `main.py`      — training (auto-resume by default)
- `predict.py`   — standalone evaluation of a saved model

## Data layout (unchanged)
```
data/
  id_prop.csv        # cif_id,target
  atom_init.json
  <cif_id>.cif ...
```

## Install
```
pip install torch pymatgen tqdm numpy
```

## Train
```
python main.py --data-path /path/to/data/ --save-dir /path/to/model/ \
    --epochs 300 --batch-size 128 --workers 8
```
First run builds a graph cache inside the data dir (one-time). If the machine
shuts down (Paperspace 6h limit), just rerun the exact same command — it
auto-resumes from `<save-dir>/checkpoint.pth.tar`.

Force a fresh start: `--resume ''` (and delete old checkpoints).

## Evaluate
`main.py` already reports the final held-out test MAE. Standalone:
```
python predict.py --data-path /path/to/data/ --model-path /path/to/model/model_best.pth.tar
```

## Notes
- Old CrysAE pretrained weights are NOT compatible with this architecture and
  are not needed at this data scale; the model trains from scratch.
- `--feature-selector` re-enables the CrysXPP mask if the paper narrative needs it.
- To push below ~0.03 at 29k train crystals: train 3–5 seeds
  (`--seed 1 --save-dir ../model_s1/` etc.) and average their predictions.
