"""Locked, sample-disjoint OrganAMNIST inductive evaluation on the BCPT server."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch

def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lock", type=Path, default=Path(__file__).with_name("locked_config.json"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--development-indices", type=Path, nargs=4, required=True,
                   help="The exact four development index arrays, in order, saved as .npy or .npz with key indices")
    return p.parse_args()
METRICS = ["ACC", "BalancedACC", "MacroF1", "ARI", "NMI", "WorstClassRecall"]
METHODS = ["BCPT-Med", "Spherical-k-means (augmented)", "Spherical-k-means", "Spectral-kNN (Nystrom)"]

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def save_csv(frame, path, index=True):
    temp = path.with_suffix(".tmp")
    frame.to_csv(temp, index=index)
    os.replace(temp, path)

def main():
    global m, LOCK, SEEDS, OUT
    a = arguments()
    import bcpt as m
    LOCK = json.loads(a.lock.read_text())
    SEEDS = LOCK["seeds"]
    OUT = a.out
    source_hash = hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
    require(source_hash == LOCK["bcpt_sha256"], "bcpt.py differs from the locked source")
    require(SEEDS == [0, 1, 2, 3, 4], "Unexpected locked seeds")
    require(LOCK["fused_head"] == "mlp" and LOCK["candidates"] == 1, "Unexpected locked architecture")
    require(LOCK["prediction_mode"] == "selected" and not LOCK["baseline_candidates"] and not LOCK["split_merge"], "Unexpected selection settings")
    require(torch.cuda.is_available(), "CUDA is not available")
    cfg = copy.deepcopy(m.CFG)
    cfg.data_split = "train"
    cfg.fused_head = LOCK["fused_head"]
    cfg.prediction_mode = LOCK["prediction_mode"]
    cfg.use_baseline_candidates = LOCK["baseline_candidates"]
    cfg.use_split_merge = LOCK["split_merge"]
    cfg.lambda_xview = LOCK["lambda_xview"]
    cfg.epochs = LOCK["epochs"]
    cfg.batch_size = LOCK["batch_size"]
    cfg.fusion_mode = "fixed"
    cfg.view_weights = (LOCK["dino_weight"], LOCK["biomedclip_weight"])
    cfg.spectral_weight = LOCK["spectral_weight"]
    cfg.spectral_drop_trivial = True
    cfg.ema_half_life_epochs = 5.
    subsets = []
    for path in a.development_indices:
        if path.suffix == ".npz":
            with np.load(path, allow_pickle=False) as data:
                subsets.append(np.asarray(data["indices"], dtype=np.int64).ravel())
        else:
            subsets.append(np.load(path, allow_pickle=False).astype(np.int64).ravel())
    used = np.concatenate(subsets)
    require(all(len(x) == 6491 for x in subsets), "Unexpected development subset size")
    require(len(np.unique(used)) == len(used), "Development subsets overlap")
    ref = np.concatenate(subsets[2:4])
    views, labels_eval, k, _ = m.load_medmnist_views("organamnist", split="train", image_size=m.IMAGE_SIZE, device=m.DEVICE)
    n = len(views[0])
    require(k == 11, "Unexpected cluster count")
    require(all(len(v) == n for v in views) and len(labels_eval) == n, "Feature/label length mismatch")
    require(np.all((used >= 0) & (used < n)), "Development indices are out of range")
    hold = np.setdiff1d(np.arange(n), used)
    require(len(hold) > 0 and not np.intersect1d(ref, hold).size, "Invalid holdout")
    OUT.mkdir(parents=True, exist_ok=True)
    config = dict(locked_config=LOCK, training_config=m._config_json_safe(cfg), reference_count=len(ref), holdout_count=len(hold), protocol="sample_disjoint_inductive_holdout")
    config_file = OUT / "config.json"
    if config_file.exists():
        require(json.loads(config_file.read_text()) == config, "Existing holdout config differs")
        require(np.array_equal(np.load(OUT / "reference_indices.npy", allow_pickle=False), ref), "Reference indices differ")
        require(np.array_equal(np.load(OUT / "holdout_indices.npy", allow_pickle=False), hold), "Holdout indices differ")
    else:
        np.save(OUT / "reference_indices.npy", ref)
        np.save(OUT / "holdout_indices.npy", hold)
        config_file.write_text(json.dumps(config, indent=2))
    print(f"REFERENCE={len(ref)} HOLDOUT={len(hold)} K={k} LOCKED WEIGHT={cfg.spectral_weight}", flush=True)
    tr, te = [v[ref] for v in views], [v[hold] for v in views]
    del views
    print("BUILDING REFERENCE GRAPH", flush=True)
    G = m.build_consensus_graph(tr, k_nn=cfg.k_nn, chunk_size=cfg.knn_chunk_size, device=m.DEVICE)
    dim = k-1 if cfg.spectral_dim == "K-1" else k if cfg.spectral_dim is None else int(cfg.spectral_dim)
    phi_tr = m.compute_spectral_coordinates(G, dim, drop_trivial=cfg.spectral_drop_trivial)
    require(np.all(G["eigenvalues"] > 1e-8), "Nonpositive or unstable Nystrom eigenvalues")
    print("NYSTROM EXTENSION", flush=True)
    phi_te = m.nystrom_extend_spectral(te, tr, G, cfg.k_nn)
    ftr, atr = m.build_augmented_features(tr, phi_tr, use_spectral=True, spectral_weight=cfg.spectral_weight, view_weights=cfg.view_weights)
    fte, ate = m.build_augmented_features(te, phi_te, use_spectral=True, spectral_weight=cfg.spectral_weight, view_weights=cfg.view_weights)
    require(np.isfinite(ate).all() and np.isfinite(atr).all(), "Invalid augmented features")
    predictions = {}
    keys = ["bcpt", "anchor", "kmeans", "spectral"]
    for seed in SEEDS:
        path = OUT / f"predictions_seed_{seed}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as data:
                require(np.array_equal(data["holdout_indices"], hold), "Existing saved predictions have different holdout IDs")
                preds = [data[key].copy() for key in keys]
            require(all(x.shape == (len(hold),) and np.all((x >= 0) & (x < k)) for x in preds), "Invalid saved predictions")
            predictions[seed] = preds
            print(f"[RESUME] seed={seed}", flush=True)
            continue
        print(f"===== TRAINING SEED {seed} =====", flush=True)
        anchor = m.spherical_kmeans_labels(atr, k, cfg.anchor_n_init, seed+40000)
        cand = m.train_one_candidate(tr, atr, G, k, cfg, seed=seed*10007+17, device=m.DEVICE, verbose=True, shared_anchor=anchor)
        selected = m.select_bcpt_head([cand], atr, G, k, cfg, views=tr)
        require(selected["output_type"] == "trained" and not selected["fallback"], "Nonlearned output or fallback detected")
        model = selected["model"].to(m.DEVICE).eval()
        X = torch.as_tensor(ate, dtype=torch.float32, device=m.DEVICE)
        with torch.inference_mode():
            pred_bcpt = m.predict_all(model, X).argmax(dim=1).cpu().numpy()
        model.cpu()
        pred_anchor = (ate @ m._anchor_centers(atr, anchor[0], k).T).argmax(axis=1)
        km, _ = m.spherical_kmeans_labels(ftr, k, cfg.anchor_n_init, seed)
        pred_km = (fte @ m._anchor_centers(ftr, km, k).T).argmax(axis=1)
        spec = m.KMeans(n_clusters=k, n_init=20, max_iter=500, random_state=seed).fit(phi_tr)
        pred_spec = spec.predict(phi_te)
        preds = [pred_bcpt, pred_anchor, pred_km, pred_spec]
        require(all(x.shape == (len(hold),) and np.all((x >= 0) & (x < k)) for x in preds), "Invalid predictions")
        temp = path.with_suffix(".tmp.npz")
        np.savez_compressed(temp, **dict(zip(keys, preds)), holdout_indices=hold)
        os.replace(temp, path)
        predictions[seed] = preds
        print(f"[COMPLETED] seed={seed} occupied_clusters={len(np.unique(pred_bcpt))}/{k}", flush=True)
        del cand, selected, model, X
        torch.cuda.empty_cache()

    # No evaluation labels enter training, spectral extension, or model selection.
    print("===== ALL PREDICTIONS FROZEN =====", flush=True)
    y = np.asarray(labels_eval, dtype=np.int64).ravel()[hold]
    rows = [dict(dataset="organamnist", seed=seed, method=method, spectral_weight=cfg.spectral_weight, n_reference=len(ref), n_holdout=len(hold), occupied_clusters=len(np.unique(pred)), **m.evaluate_clustering(y, pred))
            for seed, preds in predictions.items() for method, pred in zip(METHODS, preds)]
    df = pd.DataFrame(rows)
    require(len(df) == 20 and np.isfinite(df[METRICS].to_numpy()).all(), "Incomplete or invalid metrics")
    save_csv(df, OUT / "per_seed_results.csv", index=False)
    means = df.groupby("method")[METRICS].mean()*100
    std = df.groupby("method")[METRICS].std(ddof=1)*100
    save_csv(means, OUT / "mean_results.csv")
    save_csv(std, OUT / "std_results.csv")
    table = means.astype(object)
    for col in METRICS:
        table[col] = [f"{a:.2f} ± {b:.2f}" for a,b in zip(means[col],std[col])]
    save_csv(table, OUT / "paper_table.csv")
    delta = (df[df.method == METHODS[0]].set_index("seed")[METRICS] - df[df.method == METHODS[1]].set_index("seed")[METRICS])*100
    paired = pd.DataFrame({"Gain_pp":delta.mean(),"SD_pp":delta.std(ddof=1),"Wins":(delta>0).sum(),"Losses":(delta<0).sum(),"Ties":(delta==0).sum()})
    save_csv(paired, OUT / "paired_improvements.csv")
    recall = df.groupby("method")[[c for c in df if c.startswith("Recall_class_")]].mean().T*100
    save_csv(recall, OUT / "per_class_recall.csv")
    print("===== INDUCTIVE MEAN PERFORMANCE (%) =====\n", means.round(4).to_string())
    print("===== INDUCTIVE STANDARD DEVIATION (pp) =====\n", std.round(4).to_string())
    print("===== PAIRED INDUCTIVE IMPROVEMENTS =====\n", paired.round(4).to_string())
    print("===== HELD-OUT PER-CLASS RECALL (%) =====\n", recall.round(4).to_string())
    print("RESULT DIRECTORY:", OUT)
    print("===== INDUCTIVE GENERALIZATION COMPLETED =====")

if __name__ == "__main__":
    main()
