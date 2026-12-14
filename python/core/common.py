from __future__ import annotations
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import subprocess
import json
import math
import os
from pathlib import Path
import platform
import random
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

ROOT = Path(__file__).resolve().parents[2]
from python.core.checkpoint_io import atomic_write_json
from python.core.environment_metadata import collect_environment_metadata
from python.core import CpsoConfig, native_build_info, native_version
from python.core.native import _load_library
BOUNDS = {
    "sphere": (-100,100), "rastrigin": (-5.12,5.12), "rosenbrock": (-5,10),
    "ackley": (-32.768,32.768), "griewank": (-600,600), "salomon": (-100,100),
}
FLOOR = 1e-14


def scalar_objective(name: str, x: np.ndarray) -> float:
    """Independent scalar benchmark evaluation (used to audit native outputs)."""
    if name == "sphere":
        return math.fsum(float(v)**2 for v in x)
    if name == "rastrigin":
        return 10*len(x) + math.fsum(float(v)**2-10*math.cos(2*math.pi*float(v)) for v in x)
    if name == "rosenbrock":
        return math.fsum(100*(float(b)-float(a)**2)**2+(1-float(a))**2 for a,b in zip(x[:-1],x[1:]))
    if name == "ackley":
        d=len(x)
        return -20*math.exp(-.2*math.sqrt(math.fsum(float(v)**2 for v in x)/d))-math.exp(math.fsum(math.cos(2*math.pi*float(v)) for v in x)/d)+20+math.e
    if name == "griewank":
        prod=1.0
        for i,v in enumerate(x):
            prod*=math.cos(float(v)/math.sqrt(i+1))
        return math.fsum(float(v)**2 for v in x)/4000.0-prod+1.0
    if name == "salomon":
        r=math.sqrt(math.fsum(float(v)**2 for v in x))
        return 1.0-math.cos(2*math.pi*r)+0.1*r
    raise ValueError(name)


def configuration(d, seed, topo, n, it, dt, benchmark="inverse_diffusion"):
    name = topo.split("_k")[0] if topo.endswith(("_k4", "_k8")) else topo
    kwargs = {}
    if name == "grid_von_neumann":
        div = [x for x in range(2, math.isqrt(n) + 1) if n % x == 0]
        if not div:
            raise ValueError("Grid topology requires a composite population size")
        rows = max(div)
        kwargs = {"grid_rows": rows, "grid_columns": n // rows}
    bound = 5.12 if benchmark == "rastrigin" else 2.0
    cfg = CpsoConfig(
        lower_bounds=(-bound,) * d, upper_bounds=(bound,) * d,
        population_size=n, iterations=it, seed=seed, dt=dt,
        mu_max=0.9, mu_min=0.4, cognitive=2.05, social=2.05,
        initial_velocity_fraction=0.1, boundary_restitution=0.5,
        topology=name, topology_degree=8 if topo == "random_k8" else 4,
        topology_rewiring_probability=0.15, **kwargs,
    )
    cfg.validate()
    return cfg

FUNCTIONS = list(BOUNDS)
TOPOS = ['global','ring','grid_von_neumann','wheel','random_k4','random_k8','small_world_k4','scale_free_k4']
LABELS = {'global':'Global','ring':'Ring','grid_von_neumann':'Von Neumann','wheel':'Star',
          'random_k4':'Random 4','random_k8':'Random 8','small_world_k4':'Small-world','scale_free_k4':'Scale-free'}
FLOOR = 1e-16


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()


def freeze(path, value):
    value = json.loads(json.dumps(value,allow_nan=False))
    path = Path(path)
    if path.exists():
        if read(path) != value:
            raise ValueError(f'Frozen protocol differs: {path}. Use a new --output directory.')
    else:
        atomic_write_json(path,value)
    return path


def provenance():
    lib = Path(_load_library()._name)
    paths = sorted((ROOT/'python').rglob('*.py')) + [ROOT/'cpso.py']
    return {'native_binary_sha256':sha(lib),'native_version':native_version(),
            'native_build':native_build_info(),
            'runtime':dict(python=sys.version,machine=platform.machine(),
                packages={k:importlib.metadata.version(k) for k in ['numpy','scipy','pandas','matplotlib']},
                thread_environment={k:os.environ.get(k) for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','CPSO_THREADPOOL_CHUNK']}),
            'sources':{str(p.relative_to(ROOT)):sha(p) for p in paths}}


def prepare(folder, design):
    freeze(folder/'protocol.json',design)
    freeze(folder/'provenance.json',provenance())
    if not (folder/'environment.json').exists():
        atomic_write_json(folder/'environment.json',collect_environment_metadata(
            native_version=native_version(),native_build_info=native_build_info()))


def csv(path, rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(path,index=False)


def holm(p):
    p=np.asarray(p,float)
    if not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        raise ValueError('Invalid p-values')
    order=np.argsort(p); result=np.empty_like(p)
    result[order]=np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    return result


def paired_effect(values, reps=4000):
    x=np.asarray(values,float)
    if x.ndim!=1 or not len(x) or not np.isfinite(x).all():
        raise ValueError('Invalid paired effects')
    rng=np.random.default_rng(17319)
    boot=x[rng.integers(len(x),size=(reps,len(x)))].mean(axis=1)
    nonzero=x[np.abs(x)>1e-12]
    p=1. if not len(nonzero) else float(wilcoxon(nonzero,method='auto').pvalue)
    ranks=rankdata(np.abs(nonzero))
    biserial=0. if not len(nonzero) else float(np.sum(np.sign(nonzero)*ranks)/ranks.sum())
    return dict(effect=float(x.mean()),lo=float(np.quantile(boot,.025)),hi=float(np.quantile(boot,.975)),
                p=p,rank_biserial=biserial,n_pairs=len(x),wins=int((x<-1e-12).sum()),
                ties=int((np.abs(x)<=1e-12).sum()),losses=int((x>1e-12).sum()))


def native_config(benchmark,d,seed,iterations,dt,topology='global',population=64):
    cfg=configuration(d,seed,topology,population,iterations,dt,benchmark)
    lo,hi=(-2.,2.) if benchmark=='inverse_diffusion' else BOUNDS[benchmark]
    return replace(cfg,lower_bounds=(lo,)*d,upper_bounds=(hi,)*d)


def cached_run(folder,key,execute):
    path=folder/'runs'/(fingerprint(key)+'.json')
    if path.exists():
        r=read(path)
        if r['key']!=key or r.get('result_sha256')!=fingerprint(r['result']):
            raise ValueError('Incompatible or modified cached run')
        return r['result']
    result=execute()
    atomic_write_json(path,dict(key=key,result=result,result_sha256=fingerprint(result)))
    return result


def shuffled(jobs,seed):
    jobs=list(jobs);random.Random(seed).shuffle(jobs);return jobs


def normalized_score(best,initial):
    if initial<=0 or not math.isfinite(initial): raise ValueError('Invalid normalization reference')
    return np.log10(np.clip(np.asarray(best,float)/initial,FLOOR,1.))


def graph_statistics(adjacency):
    """Retained graph diagnostic used by the native regression checks."""
    from scipy.sparse.csgraph import shortest_path
    a=np.asarray(adjacency,bool).copy();np.fill_diagonal(a,False);degree=a.sum(axis=1)
    clustering=[]
    for neighbors in a:
        ids=np.flatnonzero(neighbors);k=len(ids)
        clustering.append(float(a[np.ix_(ids,ids)].sum()/(k*(k-1))) if k>1 else 0.)
    distances=shortest_path(a.astype(float),directed=False,unweighted=True)
    off=distances[~np.eye(len(a),dtype=bool)]
    return dict(mean_degree=float(degree.mean()),min_degree=int(degree.min()),max_degree=int(degree.max()),
        clustering=float(np.mean(clustering)),connected=bool(np.isfinite(off).all()),
        mean_path=float(off.mean()) if np.isfinite(off).all() else None,
        adjacency_sha256=hashlib.sha256(a.tobytes()).hexdigest())


