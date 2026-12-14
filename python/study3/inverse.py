"""Native comparisons with completed-batch time and FE accounting."""
import ctypes as c
import numpy as np
from python.core.native import _load_library

ORDER = ('classic_gbest','inertia_gbest','constriction_gbest','inertia_lbest_ring',
         'clpso','slpso','spso2011','fips_ring','cso','dms_pso')


def baseline(key, settings, budget, work, schedule, seconds):
    f = _load_library().cpso_inverse_baseline
    ptr = c.POINTER(c.c_double)
    f.argtypes = [c.c_int]*5+[c.c_ulonglong,c.c_int,c.c_double,c.c_int,
                               ptr,c.c_int,ptr,c.POINTER(c.c_int)]
    f.restype = c.c_int
    n = settings['population']
    rows = np.empty((2+2*budget//n,3),float)
    elapsed,discard = c.c_double(),c.c_int()
    count = f(ORDER.index(key['method']),n,key['dimension'],work,settings['workers'],
              key['seed'],budget,seconds,schedule or (budget-n)//n,
              rows.ctypes.data_as(ptr),len(rows),c.byref(elapsed),c.byref(discard))
    if count<0:
        raise RuntimeError(f"Native baseline failed: {key}, status={count}")
    return dict(rows=[[int(fe),s,v] for fe,s,v in rows[:count].tolist()],
                elapsed=elapsed.value,fe=int(rows[count-1,0]) if count else 0,
                value=float(rows[count-1,2]) if count else None,
                discarded_evaluations=discard.value,implementation='cpp_inverse')
