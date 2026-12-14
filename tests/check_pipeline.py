"""Small integration checks, independent of optional benchmark packages."""
from unittest import TestCase
from pathlib import Path
import tempfile
from python.study2.run import design,grid
from python.study3.study3_execution import run_job,BASELINES
from python.study3.inverse import ORDER
from python.study3.run import design as competition
from python.study2.select import configure
from python.statistics.competition import summarize


def run(method,workers,backend='particle',time=False):
    key=dict(function='inverse_diffusion',method=method,seed=787,dimension=6,budget=.05 if time else 1600)
    recipe=dict(topology='random_k8',dt=.38125,coordinate=True,adaptation='fixed',
                local_search=True,partial_restart=True,quadratic_local=True)
    opt=dict(recipe=recipe if method=='cpso_selected' else None,population=64,
             batch=32,workers=workers,backend=backend)
    proto=dict(methods={method:opt},stage='time' if time else 'fe',suite='native',rk4_steps=16,
               time_cap_fe=640000,schedule_iterations=1000)
    return run_job(None,proto,key)


class Tests(TestCase):
    def tearDown(self):
        configure('dynamic',1)

    def test_grid(self):
        self.assertEqual(len(grid(32)),13)
        jobs=design('paper',32)
        self.assertEqual({j['graph'] for j in jobs},set(range(8)))
        for j in jobs:
            if j['suite'].startswith('weak'):
                self.assertEqual(j['n'],int(j['suite'][4:])*j['limit'])

    def test_all_baselines(self):
        self.assertEqual(set(ORDER),set(BASELINES))
        for m in ORDER:
            a,b=run(m,1),run(m,2)
            self.assertEqual(a['fe'],1600)
            self.assertEqual([(x,z) for x,y,z in a['trace']],[(x,z) for x,y,z in b['trace']])
            self.assertTrue(all(s<.05 for _,s,_ in run(m,2,time=True)['trace']))

    def test_invariance(self):
        ref=run('cpso_selected',1)
        for policy,chunk in [('dynamic',4),('static',1)]:
            configure(policy,chunk)
            for backend in ('master','particle','fused'):
                result=run('cpso_selected',2,backend)
                self.assertEqual(result['fe'],1600)
                self.assertEqual([(x,z) for x,y,z in ref['trace']],[(x,z) for x,y,z in result['trace']])
                self.assertTrue(all(s<.05 for _,s,_ in run('cpso_selected',2,backend,True)['trace']))

    def test_budgets(self):
        for n in (64,100,128):
            selected=dict(method=dict(population=n,batch=n//2,workers=2,backend='master'))
            for suite in ['native','inverse']:
                p=competition('paper',suite,selected)
                self.assertEqual(len(p['methods']),11)
                self.assertEqual(p['budget']%n,0)
                self.assertEqual(len(set(x['workers'] for x in p['methods'].values())),1)
