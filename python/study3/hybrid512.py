"""Fixed-size Study III extension. Only the CPSO solver changes."""
import itertools
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

from python.core.common import ROOT, cached_run, freeze, prepare, shuffled, read, provenance, fingerprint
from python.study2.run import bind, config
from python.study2.select import configure
from .run import design, jobs, process
from .study3_execution import run_job


def candidate(topology='random_k8', batch=32):
    return dict(population=512, workers=32, batch=batch, backend='fused',
                schedule='dynamic', chunk=1, recipe=dict(
                    dt=config(1)['dt'], topology=topology, coordinate=True,
                    adaptation='hybrid512', local_search=True, partial_restart=True,
                    quadratic_local=True))


def protocol(profile, suite, chosen):
    # Reuse the exact original baseline design, including its 64-particle swarms.
    spec = design(profile, suite, dict(method=dict(population=64, workers=32)))
    spec['selection'] = chosen
    method = chosen['method'].copy()
    spec['methods']['cpso_selected'] = method
    spec['processes'] = 1 if suite == 'inverse' else 32
    if suite != 'inverse':
        method.update(backend='particle', workers=1)
    if profile == 'smoke':
        spec['budget'] = 2048
    for budget in [spec['budget'], spec['time_cap_fe']]:
        if budget < 512 or (budget - 512) % method['batch']:
            raise ValueError('Incomplete CPSO batch')
    return spec


def cache_job(folder, spec, key):
    # Scalar callbacks (including COCO logging) must stay process-local.
    os.environ.pop("CPSO_BIND", None)  # let the OS distribute independent jobs
    cached_run(folder, key, lambda: run_job(folder, spec, key))


def fill_cache(folder, spec):
    tasks = shuffled(jobs(spec), 728031)
    if any(key['axis'] != 'fe' for key in tasks):
        raise ValueError('Timed comparisons must run exclusively')
    with ProcessPoolExecutor(spec['processes'], mp_context=get_context('spawn')) as pool:
        futures = [pool.submit(cache_job, folder, spec, key) for key in tasks]
        for i, future in enumerate(as_completed(futures), 1):
            future.result()
            if i % 20 == 0 or i == len(tasks):
                print(folder, 'cached', i, '/', len(tasks), flush=True)


def select():
    """Optional joint topology/batch selection. No baseline or paper scores."""
    from scipy.stats import rankdata
    import numpy as np
    folder = Path('results/pso512/development')
    candidates = [candidate(t,b) for t,b in itertools.product(
        ['random_k8','global','small_world_k4'], [32,64])]
    budgets = [6400,12800,25600,51200,102400]
    seeds = list(range(790100,790105))
    functions = ['inverse_diffusion','ackley','rosenbrock','rastrigin']
    prepare(folder, dict(candidates=candidates, budgets=budgets, seeds=seeds,
                         functions=functions, dimension=100, rk4_steps=512))
    ranks = []
    for budget, seed, function in itertools.product(budgets, seeds, functions):
        scores = []
        for i, method in enumerate(candidates):
            key = dict(function=function, dimension=100, instance=0, seed=seed,
                       method='cpso_selected', budget=budget, axis='fe', candidate=i)
            if function != 'inverse_diffusion':
                key.update(instance=seed, variant='rotated')
                method = method | dict(backend='particle', workers=1)
            spec = dict(stage='fe', suite='native', rk4_steps=512,
                        methods={'cpso_selected':method})
            r = cached_run(folder, key, lambda: run_job(folder, spec, key))
            scores.append(r['value'])
        ranks.append(rankdata(scores))
        print('development', budget, seed, function, flush=True)
    means = np.mean(ranks, axis=0)
    selected = dict(method=candidates[int(means.argmin())],
                    criteria='mean paired rank', ranks=means.tolist())
    freeze(folder/'selected.json', selected)
    freeze(folder/'seal.json', dict(sha256=fingerprint(selected)))


def main(profile, mode, suites):
    if profile != 'smoke':
        bind(32)
        os.environ['CPSO_BIND'] = '1'
    configure('dynamic', 1)
    if mode == 'select':
        return select()
    if mode == 'selected':
        dev = Path('results/pso512/development')
        if read(dev/'provenance.json') != provenance():
            raise SystemExit('Development environment differs from the selected build')
        chosen = read(dev/'selected.json')
        if fingerprint(chosen) != read(dev/'seal.json')['sha256']:
            raise SystemExit('Selection checksum mismatch')
        if chosen['method'] not in [candidate(t,b) for t in
                ('random_k8','global','small_world_k4') for b in (32,64)]:
            raise SystemExit('Unknown selected configuration')
    else:
        chosen = dict(method=candidate(), criteria='fixed')
    for suite in suites:
        spec = protocol(profile, suite, chosen)
        folder = Path('results/pso512')/mode/profile/suite
        prepare(folder, spec)
        if suite == 'cec' and profile == 'paper':
            for n in (13,14):
                subprocess.run([sys.executable, ROOT/'python/study3/probe_cec905.py',str(n)],check=True)
        if suite != 'inverse':
            fill_cache(folder, spec)
        process(folder, spec, suite == 'inverse')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
