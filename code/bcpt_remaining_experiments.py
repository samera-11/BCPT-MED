#!/usr/bin/env python3
"""Matched BCPT-Med remaining paper experiments. Requires the locked bcpt.py.
No downloaded data, no test-label model selection, no fallback substitution.
"""
from __future__ import annotations
import argparse, copy, hashlib, json, math, os, sys, time, traceback
from pathlib import Path
from collections import defaultdict

DATASETS = ('bloodmnist', 'dermamnist', 'organamnist', 'tissuemnist')
PRIMARY = DATASETS[:3]
SEEDS = (0,1,2,3,4)
METRICS = ('ACC','NMI','ARI','MacroF1','BalancedACC','WorstClassRecall','RareClassRecall')
CALIB = ('mean_interval_width','effective_n','component_containment','marginal_l1_error','source_spread')
STAGES = ('ablation','sensitivity','calibration','longtail','baselines')
# Each entry is a single change relative to the locked model.
ABLATIONS = {
    'point_marginal': {'marginal_mode':'point'},
    'shared_teacher_interval': {'marginal_mode':'shared_teacher'},
    'midpoint_projected': {'transport_mode':'midpoint_projected'},
    'without_reject': {'reject_mode':'none'},
    'constant_reject_cost': {'reject_mode':'constant'},
    'without_spectral': {'use_spectral_input':False},
    'without_anchor_retention': {'use_anchor_retention':False},
    'with_split_merge': {'use_split_merge':True},
    'without_ot_loss': {'lambda_ot_max':0.},
    'without_prototype_separation': {'lambda_sep':0.},
    'without_occupancy_floor': {'lambda_floor':0.},
    'without_self_label_loss': {'self_label_weight':0.},
    'beta_0': {'beta':0.},
    'without_batch_slack': {'use_batch_slack':False},
}
SENSITIVITY = {
    'knn_10': {'k_nn':10}, 'knn_30': {'k_nn':30},
    'spectral_dim_Kminus1': {'spectral_dim':'K-1'},
    'spectral_weight_015': {'spectral_weight':.15}, 'spectral_weight_070': {'spectral_weight':.70},
    'beta_0': {'beta':0.}, 'beta_09': {'beta':.9},
    'ema_half_2': {'ema_half_life_epochs':2.}, 'ema_half_10': {'ema_half_life_epochs':10.},
    'epsilon_004': {'ot_epsilon':.04}, 'epsilon_010': {'ot_epsilon':.10},
    'rho_end_085': {'rho_end':.85}, 'rho_end_099': {'rho_end':.99},
    'margin_001': {'minimum_radius_fraction':.01}, 'margin_004': {'minimum_radius_fraction':.04},
    'without_batch_slack': {'use_batch_slack':False},
}
BASELINES = ('spherical_kmeans','augmented_anchor','spectral_knn','euclidean_kmeans_aug','minibatch_kmeans_aug','diag_gmm_aug','scan_fs_aug')
BASELINE_NAMES = {'spherical_kmeans':'Spherical-k-means','augmented_anchor':'Spherical-k-means (augmented)','spectral_knn':'Spectral-kNN (same graph)','euclidean_kmeans_aug':'Euclidean k-means (augmented)','minibatch_kmeans_aug':'MiniBatch k-means (augmented)','diag_gmm_aug':'Diagonal GMM (augmented)','scan_fs_aug':'SCAN-FS (anchor-init, augmented)'}

def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=(*STAGES,'all','plan','summary','self-test'), default='ablation')
    p.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(PRIMARY))
    p.add_argument('--seeds', default='0,1,2,3,4')
    p.add_argument('--project', type=Path, default=Path(__file__).resolve().parent)
    p.add_argument('--lock', type=Path, default=None)
    p.add_argument('--out', type=Path, default=None)
    p.add_argument('--variants', nargs='+', help='Filter named variants; locked reference always included for ablation, sensitivity and calibration')
    p.add_argument('--retry-failed', action='store_true')
    p.add_argument('--allow-cpu', action='store_true', help='Debug only; not paper GPU protocol')
    p.add_argument('--quiet', action='store_true')
    a=p.parse_args(); a.seeds=tuple(int(s) for s in a.seeds.split(','))
    if len(set(a.seeds))!=len(a.seeds) or not set(a.seeds)<=set(SEEDS) or not a.seeds: p.error('Seeds must be a nonempty unique subset of 0,1,2,3,4')
    if len(set(a.datasets))!=len(a.datasets): p.error('Duplicate datasets')
    a.project=a.project.expanduser().resolve()
    a.lock=(a.lock or a.project/'results/final_paper_bcpt/locked_config.json').expanduser().resolve()
    a.out=(a.out or a.project/'results/final_paper_bcpt/remaining').expanduser().resolve()
    return a

def jobs_for(stage, datasets, seeds, variants=None):
    stages=STAGES if stage in ('all','plan') else (stage,)
    entries={}
    def add(condition, variant, cfg, kind='bcpt'):
        entries[(condition,variant)]={'condition':condition,'variant':variant,'changes':cfg,'kind':kind}
    if any(s in stages for s in ('ablation','calibration','sensitivity','baselines')):
        add('clean','locked',{})
    if 'ablation' in stages:
        for n,c in ABLATIONS.items(): add('clean',n,c)
    if 'calibration' in stages:
        for n in ('point_marginal','shared_teacher_interval'): add('clean',n,ABLATIONS[n])
    if 'sensitivity' in stages:
        for n,c in SENSITIVITY.items(): add('clean',n,c)
    if 'longtail' in stages:
        for ir in (10,50,100):
            for name in ('locked',*BASELINES[:3]): add(f'IR{ir}',name,{},'bcpt' if name=='locked' else 'baseline')
    if 'baselines' in stages:
        for name in BASELINES: add('clean',name,{},'baseline')
    if variants:
        unknown=set(variants)-{v['variant'] for v in entries.values()}
        if unknown: raise ValueError(f'Unknown variants for stage {stage}: {sorted(unknown)}')
        entries={k:v for k,v in entries.items() if v['variant'] in variants or (v['condition']=='clean' and v['variant']=='locked')}
    return [dict(dataset=d,seed=s,**v) for d in datasets for v in entries.values() for s in seeds]

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for piece in iter(lambda:f.read(1024*1024),b''): h.update(piece)
    return h.hexdigest()

def atomic_json(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n'); os.replace(tmp,path)

def native(obj):
    # Convert ndarray / numpy scalar / nonfinite values for strict JSON.
    if isinstance(obj,dict): return {str(k):native(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)): return [native(v) for v in obj]
    if hasattr(obj,'tolist'): return native(obj.tolist())
    if isinstance(obj,float) and not math.isfinite(obj): return None
    return obj

def job_path(out,j): return out/'jobs'/j['dataset']/j['condition']/j['variant']/f"seed_{j['seed']}.json"

def load_runtime(a):
    # Import only on actual runs; plan/summary/self-test work without Torch.
    if not a.lock.is_file(): raise FileNotFoundError(f'Locked config not found: {a.lock}')
    lock=json.loads(a.lock.read_text()); code=a.project/'bcpt.py'
    if not code.is_file(): raise FileNotFoundError(code)
    actual=digest(code)
    if lock.get('bcpt_sha256')!=actual: raise RuntimeError('bcpt.py hash differs from locked_config.json. Restore the exact locked source; do not change lock to bypass.')
    expected={'seeds':list(SEEDS),'fused_head':'mlp','candidates':1,'epochs':60,'batch_size':512,'dino_weight':.5,'biomedclip_weight':.5,'spectral_weight':.35,'lambda_xview':0.,'prediction_mode':'selected','baseline_candidates':False,'split_merge':False}
    for key,value in expected.items():
        if lock.get(key)!=value: raise RuntimeError(f'Unexpected lock {key}: {lock.get(key)!r} vs {value!r}')
    sys.path.insert(0,str(a.project)); os.environ['BCPT_PROJECT_ROOT']=str(a.project)
    import bcpt as m
    import torch
    if Path(m.__file__).resolve()!=code.resolve(): raise RuntimeError('Wrong bcpt module imported')
    if not torch.cuda.is_available() and not a.allow_cpu: raise RuntimeError('CUDA unavailable. Activate sis-pt-sam; --allow-cpu is debugging only.')
    base=copy.deepcopy(m.CFG)
    values={'data_split':'test','fused_head':'mlp','epochs':60,'batch_size':512,'view_weights':(.5,.5),'spectral_weight':.35,'fusion_mode':'fixed','lambda_xview':0.,'prediction_mode':'selected','use_baseline_candidates':False,'use_split_merge':False,'use_selection_gate':False,'use_anchor_nmi_gate':False,'use_anchor_blend':False,'use_anchor_retention':True,'use_spectral_input':True,'marginal_mode':'envelope','transport_mode':'interval','reject_mode':'reliability','use_batch_slack':True,'ema_half_life_epochs':5.,'spectral_drop_trivial':True,'cluster_count_offset':0}
    for key,value in values.items():
        if not hasattr(base,key): raise RuntimeError(f'Locked source lacks {key}')
        setattr(base,key,value)
    identity={'driver_sha256':digest(Path(__file__)), 'bcpt_sha256':actual,'lock':lock,'base_config':m._config_json_safe(base),'device_kind':m.DEVICE.type}
    manifest=a.out/'suite_config.json'
    if manifest.exists() and json.loads(manifest.read_text())!=identity: raise RuntimeError(f'Output configuration differs: use fresh --out directory or restore source. {manifest}')
    if not manifest.exists(): atomic_json(manifest,identity)
    return m,torch,base

class Cohort:
    def __init__(self,m,dataset):
        import numpy as np
        self.m=m; self.dataset=dataset
        self.views,self.y,self.k,_=m.load_medmnist_views(dataset,split='test',image_size=m.IMAGE_SIZE,device=m.DEVICE)
        self.y=np.asarray(self.y,dtype=np.int64).ravel()
        if not all(len(v)==len(self.y) for v in self.views) or set(np.unique(self.y))!=set(range(self.k)): raise RuntimeError('Invalid dataset alignment')
        self.condition=None; self.graph_key=None; self.feature_key=None; self.anchors={}
    def prepare(self,condition,cfg):
        import numpy as np
        m=self.m
        if self.condition!=condition:
            if condition=='clean': ids=np.arange(len(self.y))
            else: ids,_=m.make_long_tailed_indices(self.y,self.k,float(condition[2:]),seed=0)
            self.ids=ids; self.v=[v[ids] for v in self.views]; self.labels=self.y[ids]
            self.condition=condition; self.graph_key=None; self.feature_key=None; self.anchors={}
            self.counts=np.bincount(self.labels,minlength=self.k)
        dim=self.k-1 if cfg.spectral_dim=='K-1' else self.k if cfg.spectral_dim is None else int(cfg.spectral_dim)
        gkey=(condition,cfg.k_nn,dim,cfg.spectral_drop_trivial)
        if self.graph_key!=gkey:
            self.graph=m.build_consensus_graph(self.v,k_nn=cfg.k_nn,chunk_size=cfg.knn_chunk_size,device=m.DEVICE)
            self.phi=m.compute_spectral_coordinates(self.graph,dim,drop_trivial=cfg.spectral_drop_trivial)
            self.graph_key=gkey; self.feature_key=None; self.anchors={}
        fkey=(gkey,cfg.use_spectral_input,cfg.spectral_weight,tuple(cfg.view_weights))
        if self.feature_key!=fkey:
            self.fused,self.aug=m.build_augmented_features(self.v,self.phi,use_spectral=cfg.use_spectral_input,spectral_weight=cfg.spectral_weight,view_weights=cfg.view_weights)
            self.feature_key=fkey; self.anchors={}
    def anchor(self,seed,cfg):
        if seed not in self.anchors: self.anchors[seed]=self.m.spherical_kmeans_labels(self.aug,self.k,cfg.anchor_n_init,seed+40000)
        return self.anchors[seed]

def scan_fs(m,torch,cohort,cfg,seed):
    """Explicit controlled frozen-feature SCAN loss adaptation, NOT full original SCAN.
    Anchor-initialized same MLP, consensus neighbors, entropy coefficient 5.0.
    No self-training second stage. Weighted neighbor consistency over first ten.
    """
    import torch.nn.functional as F
    m.set_seed(seed*10007+17); device=m.DEVICE
    X=torch.as_tensor(cohort.aug,dtype=torch.float32,device=device)
    idx=torch.as_tensor(cohort.graph['consensus_idx'][:,:cfg.nbr_per_anchor],device=device,dtype=torch.long)
    weights=torch.as_tensor(cohort.graph['consensus_w'][:,:cfg.nbr_per_anchor],device=device,dtype=torch.float32)
    weights=torch.where(weights.sum(1,keepdim=True)>0,weights,torch.ones_like(weights)); weights=weights/weights.sum(1,keepdim=True).clamp_min(1e-8)
    head=m.ClusterHead(X.shape[1],cfg.hidden_dim,cfg.projection_dim,cohort.k,cfg.head_dropout).to(device)
    m.initialize_head_from_labels(head,X,cohort.anchor(seed,cfg)[0])
    optimizer=torch.optim.AdamW(head.parameters(),lr=cfg.learning_rate,weight_decay=cfg.weight_decay)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=cfg.epochs)
    head.train()
    for epoch in range(cfg.epochs):
        for ids in torch.randperm(len(X),device=device).split(cfg.batch_size):
            slot=torch.multinomial(weights[ids],1).squeeze(1); nbr=idx[ids,slot]
            p=head(F.dropout(X[ids],p=cfg.feature_dropout,training=True))[2]
            q=head(F.dropout(X[nbr],p=cfg.feature_dropout,training=True))[2]
            avg=p.mean(0); loss=-(p*q).sum(1).clamp_min(1e-8).log().mean()+5.0*(avg*avg.clamp_min(1e-8).log()).sum()
            optimizer.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(head.parameters(),cfg.grad_clip); optimizer.step()
        sched.step()
        if (epoch+1)%10==0: print(f'  SCAN-FS epoch {epoch+1}/{cfg.epochs}, loss={float(loss):.5f}',flush=True)
    return m.predict_all(head,X).argmax(1).cpu().numpy()

def run_baseline(m,torch,c,cfg,seed,name):
    from sklearn.cluster import KMeans,MiniBatchKMeans
    from sklearn.mixture import GaussianMixture
    if name=='spherical_kmeans': return m.spherical_kmeans_labels(c.fused,c.k,30,seed)[0],{}
    if name=='augmented_anchor': return c.anchor(seed,cfg)[0],{}
    if name=='spectral_knn': return KMeans(n_clusters=c.k,n_init=20,max_iter=500,random_state=seed,algorithm='lloyd').fit_predict(c.phi),{}
    if name=='euclidean_kmeans_aug': return KMeans(n_clusters=c.k,n_init=30,max_iter=300,random_state=seed,algorithm='lloyd').fit_predict(c.aug),{}
    if name=='minibatch_kmeans_aug': return MiniBatchKMeans(n_clusters=c.k,n_init=30,batch_size=512,max_iter=300,random_state=seed).fit_predict(c.aug),{}
    if name=='diag_gmm_aug':
        g=GaussianMixture(n_components=c.k,covariance_type='diag',n_init=5,max_iter=300,reg_covar=1e-5,random_state=seed).fit(c.aug)
        return g.predict(c.aug),{'solver_converged':bool(g.converged_),'solver_iterations':int(g.n_iter_)}
    if name=='scan_fs_aug': return scan_fs(m,torch,c,cfg,seed),{}
    raise ValueError(name)

def run_job(a,m,torch,base,c,j):
    import numpy as np
    path=job_path(a.out,j); cfg=copy.deepcopy(base)
    for name,value in j['changes'].items():
        if not hasattr(cfg,name): raise AttributeError(name)
        setattr(cfg,name,value)
    if path.exists():
        old=json.loads(path.read_text())
        if old['job']!=j or old['config']!=m._config_json_safe(cfg): raise RuntimeError(f'Job config conflict: {path}')
        if old['status']=='completed':
            pred=path.with_suffix('.npz')
            if not pred.is_file() or digest(pred)!=old['prediction_sha256']: raise RuntimeError(f'Prediction missing/corrupt: {pred}')
            print('[RESUME]',j['dataset'],j['condition'],j['variant'],j['seed'],flush=True); return old
        if not a.retry_failed: print('[SKIP FAILED; use --retry-failed]',path,flush=True); return old
    print('[START]',j['dataset'],j['condition'],j['variant'],j['seed'],flush=True); start=time.time()
    rec={'job':j,'config':m._config_json_safe(cfg),'status':'failed'}
    try:
        c.prepare(j['condition'],cfg); seed=j['seed']; diagnostics={}; history=[]; moves=[]
        if j['kind']=='bcpt':
            candidate=m.train_one_candidate(c.v,c.aug,c.graph,c.k,cfg,seed*10007+17,device=m.DEVICE,verbose=not a.quiet,shared_anchor=c.anchor(seed,cfg))
            history=candidate['history']; moves=candidate['split_merge_moves']
            # Preserve diagnostics even on learned-head rejection.
            rec['history']=native(history); rec['split_merge_events']=native(moves)
            selected=m.select_bcpt_head([candidate],c.aug,c.graph,c.k,cfg,views=c.v)
            if selected.get('output_type')!='trained' or selected.get('fallback'): raise RuntimeError('Strict learned-only output violated')
            pred=np.asarray(selected['probs']).argmax(1); del candidate
            _,mapping=m.clustering_accuracy(c.labels,pred)
            if len(mapping)!=c.k or len(np.unique(pred))!=c.k: raise RuntimeError('Strict learned output missing cluster')
            true=np.bincount(c.labels,minlength=c.k)/len(c.labels)
            oracle=np.array([true[mapping[q]] for q in range(c.k)])
            lower=np.asarray(selected['lower']); upper=np.asarray(selected['upper']); center=np.asarray(selected['marginal']); sources=np.asarray(selected['source_histograms'])
            sd=selected['selection_diagnostics'][selected['selected_candidate_index']]
            diagnostics={'mean_interval_width':float((upper-lower).mean()),'effective_n':float(selected['effective_n']),'component_containment':float(((oracle>=lower)&(oracle<=upper)).mean()),'marginal_l1_error':float(abs(oracle-center).sum()),'source_spread':float((sources.max(0)-sources.min(0)).mean()),'gate_would_pass':bool(sd['occupied_clusters']==c.k and sd['utility']>=sd['anchor_utility']),'utility':float(sd['utility']),'anchor_utility':float(sd['anchor_utility']),'lower':lower,'upper':upper,'center':center,'oracle_marginal_posthoc':oracle,'source_histograms':sources,'split_merge_moves':len(moves),'fallback':False,'output_type':'trained'}
            del selected
        else: pred,diagnostics=run_baseline(m,torch,c,cfg,seed,j['variant'])
        pred=np.asarray(pred,dtype=np.int64).ravel()
        if pred.shape!=c.labels.shape or not np.all((pred>=0)&(pred<c.k)): raise RuntimeError('Invalid prediction shape or cluster IDs')
        rec.update(status='completed',method='BCPT-Med' if j['kind']=='bcpt' else BASELINE_NAMES[j['variant']],metrics=m.evaluate_clustering(c.labels,pred),diagnostics=diagnostics,cluster_occupancy=np.bincount(pred,minlength=c.k),class_counts=c.counts,n_samples=len(pred),realized_IR=float(c.counts.max()/c.counts.min()))
        path.parent.mkdir(parents=True,exist_ok=True)
        p=path.with_suffix('.npz'); tmp=path.with_suffix('.tmp.npz'); np.savez_compressed(tmp,prediction=pred,labels_eval=c.labels,sample_indices=c.ids); os.replace(tmp,p)
        rec['prediction_sha256']=digest(p)
        print('[COMPLETE]',j['variant'],j['seed'],{k:round(rec['metrics'][k]*100,4) for k in METRICS},flush=True)
    except Exception as e:
        rec.update(status='failed',error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc()); print('[FAILED]',rec['error'],flush=True)
    finally:
        rec['seconds']=time.time()-start; atomic_json(path,native(rec))
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    return rec

def summarize(out, show=True):
    import numpy as np
    import pandas as pd
    records=[json.loads(p.read_text()) for p in sorted((out/'jobs').glob('*/*/*/seed_*.json'))]
    out.mkdir(parents=True,exist_ok=True); rows=[]; classes=[]; epochs=[]; diagnostics=[]; manifest=[]; moves=[]
    for r in records:
        j=r['job']; key={k:j[k] for k in ('dataset','condition','variant','seed','kind')}; manifest.append(dict(**key,status=r['status'],seconds=r.get('seconds'),error=r.get('error',''),changes=json.dumps(j['changes'],sort_keys=True)))
        if r['status']!='completed': continue
        rows.append(dict(**key,method=r['method'],n_samples=r['n_samples'],realized_IR=r['realized_IR'],occupied_clusters=sum(x>0 for x in r['cluster_occupancy']),**{k:r['metrics'][k] for k in METRICS}))
        for i,n in enumerate(r['class_counts']): classes.append(dict(**key,class_id=i,class_count=n,recall=r['metrics'].get(f'Recall_class_{i}')))
        d=r['diagnostics']; diagnostics.append(dict(**key,**{k:d.get(k) for k in (*CALIB,'gate_would_pass','utility','anchor_utility','split_merge_moves','fallback','solver_converged')}))
        for e in r.get('history',[]): epochs.append({**e,**key,'phase':'early' if e['epoch']<=20 else 'middle' if e['epoch']<=40 else 'late'})
        for x in r.get('split_merge_events',[]): moves.append({**x,**key})
    def save(name,data):
        f=out/name; tmp=f.with_suffix('.tmp'); (data if isinstance(data,pd.DataFrame) else pd.DataFrame(data)).to_csv(tmp,index=False); os.replace(tmp,f)
    planned=out/'planned_jobs.json'
    if planned.exists():
        seen={(r['dataset'],r['condition'],r['variant'],r['seed']) for r in manifest}
        for j in json.loads(planned.read_text()):
            if (j['dataset'],j['condition'],j['variant'],j['seed']) not in seen:
                manifest.append({**{k:j[k] for k in ('dataset','condition','variant','seed','kind')},'status':'pending','seconds':None,'error':'','changes':json.dumps(j['changes'],sort_keys=True)})
    save('run_manifest.csv',manifest); save('per_seed_metrics.csv',rows); save('per_class_recall.csv',classes); save('credal_diagnostics.csv',diagnostics); save('epoch_diagnostics.csv',epochs); save('split_merge_events.csv',moves)
    if not rows:
        if show: print('No completed jobs.')
        return
    if classes:
        cr=pd.DataFrame(classes); cg=cr.groupby(['dataset','condition','variant','class_id']).recall.agg(['mean','std','count']).reset_index()
        cg['mean_pct']=100*cg['mean']; cg['sd_pp']=100*cg['std']; save('per_class_recall_summary.csv',cg)
    df=pd.DataFrame(rows); groups=['dataset','condition','variant','kind','method']; stats=[]; paired=[]
    for keys,g in df.groupby(groups,sort=False):
        if g.seed.duplicated().any(): raise RuntimeError('Duplicate completed seeds')
        row=dict(zip(groups,keys),n_seeds=len(g),complete_five_seeds=set(g.seed)==set(SEEDS))
        for metric in METRICS:
            row[metric+'_mean_pct']=g[metric].mean()*100; row[metric+'_sd_pp']=g[metric].std(ddof=1)*100
        stats.append(row)
        # For every variant pair to the same-cohort same-condition locked BCPT.
        ref=df[(df.dataset==keys[0])&(df.condition==keys[1])&(df.variant=='locked')]
        if keys[2]=='locked' or ref.empty: continue
        joined=g.merge(ref,on='seed',suffixes=('_variant','_locked'),validate='one_to_one')
        for metric in METRICS:
            delta=(joined[metric+'_variant']-joined[metric+'_locked'])*100
            paired.append(dict(dataset=keys[0],condition=keys[1],variant=keys[2],metric=metric,direction='variant_minus_locked',n_pairs=len(delta),complete_five_pairs=len(delta)==5,mean_delta_pp=delta.mean(),sd_delta_pp=delta.std(ddof=1),wins=int((delta>1e-8).sum()),losses=int((delta< -1e-8).sum()),ties=int((abs(delta)<=1e-8).sum())))
    stats=pd.DataFrame(stats); save('paper_mean_sd.csv',stats); save('paired_changes.csv',paired)
    # BCPT minus its augmented anchor across clean and long-tail conditions.
    anchor=[]
    for (ds,cond),g in df.groupby(['dataset','condition']):
        b=g[g.variant=='locked']; a=g[g.variant=='augmented_anchor']; z=b.merge(a,on='seed',suffixes=('_bcpt','_anchor'))
        for metric in METRICS:
            if z.empty: continue
            d=(z[metric+'_bcpt']-z[metric+'_anchor'])*100
            anchor.append(dict(dataset=ds,condition=cond,metric=metric,n_pairs=len(d),mean_gain_pp=d.mean(),sd_gain_pp=d.std(ddof=1),wins=int((d>1e-8).sum()),ties=int((abs(d)<=1e-8).sum()),losses=int((d< -1e-8).sum())))
    save('paired_bcpt_vs_anchor.csv',anchor)
    cd=pd.DataFrame(diagnostics); cd=cd[cd.kind=='bcpt']
    if len(cd):
        cal=cd.groupby(['dataset','condition','variant'])[list(CALIB)].agg(['mean','std','count']); cal.columns=['_'.join(x) for x in cal.columns]; save('calibration_mean_sd.csv',cal.reset_index())
        gate=cd[(cd.variant=='locked')&(cd.condition=='clean')][['dataset','seed','gate_would_pass','utility','anchor_utility']].copy(); gate['output_unchanged']=True; save('selection_gate_replay.csv',gate)
    if epochs:
        ep=pd.DataFrame(epochs); fields=[x for x in ('active_bounds','any_active_bounds','ot_converged_fraction','max_row_residual','max_col_residual','max_reject_residual','mean_interval_width','accepted','rejected') if x in ep]
        if fields:
            phase=ep.groupby(['dataset','condition','variant','seed','phase'])[fields].mean().reset_index(); save('transport_phase_diagnostics.csv',phase)
    if show:
        print('\n===== COMPLETED SEEDS ONLY: PAPER MEAN (%) ====='); print(stats[['dataset','condition','variant','n_seeds','complete_five_seeds',*[m+'_mean_pct' for m in METRICS]]].round(4).to_string(index=False)); print('\nRESULT DIRECTORY:',out)

def self_test():
    import tempfile
    jobs=jobs_for('all',PRIMARY,SEEDS); assert len({(j['dataset'],j['condition'],j['variant'],j['seed']) for j in jobs})==len(jobs)
    assert len(jobs_for('calibration',('bloodmnist',),(0,)))==3
    assert len(jobs_for('ablation',('bloodmnist',),(0,)))==1+len(ABLATIONS)
    with tempfile.TemporaryDirectory() as t:
        out=Path(t)
        for j in jobs_for('baselines',('bloodmnist',),(0,1),['augmented_anchor']):
            val=.6 if j['variant']=='locked' else .5
            r={'job':j,'status':'completed','method':j['variant'],'metrics':{**{k:val for k in METRICS},'Recall_class_0':val,'Recall_class_1':val},'diagnostics':{},'cluster_occupancy':[5,5],'class_counts':[5,5],'n_samples':10,'realized_IR':1.,'seconds':1.}
            atomic_json(job_path(out,j),r)
        summarize(out)
        import pandas as pd
        f=pd.read_csv(out/'paired_bcpt_vs_anchor.csv'); assert len(f)==len(METRICS) and (abs(f.mean_gain_pp-10)<1e-8).all()
    print('SELF-TEST PASSED: unique plans, calibration reuse, partial-seed summary, paired deltas.')

def main():
    a=parse_args()
    if a.stage=='self-test': self_test(); return 0
    if a.stage=='summary': summarize(a.out); return 0
    jobs=jobs_for(a.stage,a.datasets,a.seeds,a.variants)
    if a.stage=='plan':
        from collections import Counter
        print('Planned jobs (not measured):',len(jobs))
        print('Job kind:',dict(Counter(j['kind'] for j in jobs)))
        print('By condition:',dict(Counter(j['condition'] for j in jobs)))
        for stage in STAGES: print(stage, len(jobs_for(stage,a.datasets,a.seeds)))
        return 0
    failures=0; processed=0
    # Fail-fast on simultaneous execution in the same result directory.
    import fcntl
    a.out.mkdir(parents=True,exist_ok=True)
    with open(a.out/'.run.lock','w') as lockfile:
        try: fcntl.flock(lockfile,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: raise RuntimeError('Another suite process already owns this output directory. Wait or use a separate output folder.')
        m,torch,base=load_runtime(a)
        pp=a.out/'planned_jobs.json'
        old=json.loads(pp.read_text()) if pp.exists() else []
        universe={(j['dataset'],j['condition'],j['variant'],j['seed']):j for j in old+jobs_for('all',a.datasets,SEEDS)}
        atomic_json(pp,list(universe.values()))
        for dataset in a.datasets:
            selected=[j for j in jobs if j['dataset']==dataset]
            if not selected: continue
            c=Cohort(m,dataset)
            for j in selected:
                rec=run_job(a,m,torch,base,c,j); failures+=int(rec['status']!='completed'); processed+=1
                if processed%5==0: summarize(a.out,show=False)
            del c
        summarize(a.out)
    print(f'[FINISHED] requested jobs={len(jobs)} failed/skipped_failed={failures}',flush=True)
    return int(failures>0)

if __name__=='__main__': raise SystemExit(main())
