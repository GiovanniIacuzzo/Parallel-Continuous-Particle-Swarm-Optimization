"""Prespecified plans. Pilot outputs never feed the independent paper protocol."""
from python.core.common import FUNCTIONS, TOPOS


def protocol(profile):
    if profile not in {'smoke','pilot','paper'}: raise ValueError(profile)
    smoke=profile=='smoke'; pilot=profile=='pilot'
    start=100000 if smoke else 200000 if pilot else 300000
    return dict(version=2,profile=profile,population=16 if smoke else 64,
        dt=dict(functions=FUNCTIONS[:2] if smoke else FUNCTIONS,
            dimensions=[2,4] if smoke else [30,100],
            iterations=[2,4] if smoke else [15,63,127] if pilot else [31,127,511],
            grid=[.175,.38125,1.,3.6,30.] if smoke else
                [.04,.12,.175,.25,.35,.38125,.5,.7,1.,2.,3.6,30.] if pilot else
                [.01,.02,.04,.08,.12,.175,.2,.25,.3,.35,.38125,.5,.7,1.,1.5,2.,3.,3.6,5.,7.,10.,15.,30.,50.],
            selection_seeds=list(range(start+100,start+100+(2 if smoke else 8 if pilot else 30))),
            holdout_seeds=list(range(start+200,start+200+(2 if smoke else 12 if pilot else 30))),reference=30.),
        inference=dict(bootstrap=1000 if smoke else 5000 if pilot else 10000,
                       seed=829173,alpha=.05,
                       primary='paired seed aggregates conditional on fixed functions and dimensions',
                       secondary='function-level contrasts report cross-function heterogeneity separately'))
