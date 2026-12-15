import json
import tempfile
from pathlib import Path
from unittest import TestCase
import pandas as pd
from python.statistics.competition import summarize
from python.study3.study3_execution import BASELINES
from python.study2.estimate import estimate
from python.study2.run import design,grid,points,config


class Analysis(TestCase):
    def test_inference_and_failure(self):
        with tempfile.TemporaryDirectory() as name:
            folder=Path(name)
            methods=['cpso_selected',*BASELINES]
            p=dict(name='native',tie=.01,targets=[1e-8],methods={m:dict(workers=1) for m in methods})
            observations=[]
            for i in range(6):
                for j,m in enumerate(methods):
                    key=dict(method=m,axis='fe',budget=100,function=f'f{i}',dimension=10,instance=1,seed=1)
                    value=(i+1)*(j+1)*1e-5
                    observations.append((key,dict(fe=100,value=value,elapsed=1.,optimum=0.,
                                                  implementation='fixture',trace=[[100,1.,value]])))
            summarize(folder,p,observations)
            out=folder/'analysis'
            self.assertTrue(pd.read_csv(out/'ert.csv').successes.eq(0).all())
            self.assertTrue(pd.read_csv(out/'challenges.csv').W.eq(6).all())
            self.assertEqual(len(pd.read_csv(out/'paired.csv')),10)
            self.assertEqual(len(pd.read_csv(out/'friedman.csv')),1)
            with self.assertRaises(ValueError):
                summarize(folder,p,observations[:-1])

    def test_estimate(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            plan=design('pilot',4)
            m=dict(profile='pilot',jobs=plan,grid=grid(4),dense=False,max_p=4,config=config(2))
            (root/'manifest.json').write_text(json.dumps(m))
            for i in range(len(plan)):
                (root/f'{i:06}.json').write_text('{"wall":1.0}')
            from contextlib import redirect_stdout
            from io import StringIO
            with redirect_stdout(StringIO()):
                estimate(root)
            output=json.loads((root/'estimate.json').read_text())
            self.assertGreater(output['usd_with_margin'],output['usd'])

    def test_secondary_grid(self):
        self.assertEqual(points(dict(suite='graphs'),grid(32)),[1,2,4,8,16,32])
        self.assertEqual(points(dict(suite='strong'),grid(32)),grid(32))

    def test_paper_d100(self):
        plan = design('paper',32)
        self.assertEqual({j['d'] for j in plan},{100})
        self.assertEqual({j['n'] for j in plan if j['suite']=='strong'},{64,128,256,512})
        self.assertEqual(len(plan),2820)
        self.assertEqual(sum(1+3*len(points(j,grid(32),False)) for j in plan),42780)

    def test_operating_points(self):
        from python.study2.analyze import operating_points
        with tempfile.TemporaryDirectory() as name:
            folder=Path(name)
            df=pd.DataFrame(dict(suite='strong',d=100,n=128,k=512,graph=0,
                                 backend='fused',p=[32,24,28],seconds=[1.,1.06,1.04]))
            operating_points(df,folder,0.05)
            out=pd.read_csv(folder/'operating_points.csv')
            self.assertEqual(list(out.p),[32,28,32])
