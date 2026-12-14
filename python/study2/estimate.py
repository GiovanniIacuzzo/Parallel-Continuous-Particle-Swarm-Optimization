import json
from collections import defaultdict
from statistics import median
from .run import design,config,points


def volume(j,workers,dense):
    # One serial + three backends, including one warmup, in equivalent serial RK4 steps.
    ps=points(j,workers,dense)
    return (j['it']+3)*j['k']*j['n']*(1+3*sum(1/p for p in ps))


def estimate(root):
    m=json.loads((root/'manifest.json').read_text())
    if m['profile']!='pilot':
        raise ValueError('A pilot is required')
    rates=defaultdict(list)
    for i,j in enumerate(m['jobs']):
        data=json.loads((root/f'{i:06}.json').read_text())
        rates[j['suite']].append(data['wall']/volume(j,m['grid'],m['dense'])/j['d'])
    hours=defaultdict(float)
    for j in design('paper',m['max_p'],m['dense']):
        h=median(rates[j['suite'] if j['suite']!='confirm' else 'strong'])
        hours[j['suite']]+=h*volume(j,m['grid'],m['dense'])*j['d']/3600
    cfg=config(2)
    total=sum(hours.values())
    result=dict(hours=hours,total_hours=total,usd=total*cfg['rate_usd_hour'],
                usd_with_margin=total*cfg['rate_usd_hour']*(1+cfg['margin']))
    text=json.dumps(result,indent=2)
    (root/'estimate.json').write_text(text)
    print(text,'\nStudy II only. Excludes selection, storage, network and idle time.')
