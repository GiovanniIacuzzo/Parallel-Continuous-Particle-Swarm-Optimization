"""One front door for the three CPSO campaigns."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PY = sys.executable


def run(*cmd):
    print('+', *cmd, flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


def build(parallel):
    sources = [*Path('cpp/src').glob('*.*'), *Path('cpp/include/cpso').glob('*.*')]
    if parallel:
        sources.extend(Path('study2').glob('*.cpp'))
        sources.append(Path('study2/build.sh'))
        targets = [Path('build')/name for name in ('scaling','profile','convergence')]
    else:
        sources.append(Path('CMakeLists.txt'))
        suffix = 'dylib' if sys.platform == 'darwin' else 'so'
        targets = [Path('build/lib/libcpso_serial.'+suffix)]
        os.environ['CPSO_SERIAL_LIBRARY'] = str(targets[0].resolve())
    latest = max(p.stat().st_mtime for p in sources)
    if all(t.exists() and t.stat().st_mtime >= latest for t in targets):
        return
    if parallel:
        run('bash','study2/build.sh')
    else:
        run('cmake','-S','.','-B','build','-DCMAKE_BUILD_TYPE=Release')
        run('cmake','--build','build','--parallel','4','--target','cpso_serial')


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description='CPSO · seleziona uno studio. Il profilo predefinito è smoke.')
    sub = parser.add_subparsers(dest='study',required=True)
    for name,title in [('dt','I · sensibilità e adattività'),('parallel','II · scalabilità CPU'),
                       ('pso','III · confronto con dieci PSO')]:
        p = sub.add_parser(name,help=title)
        p.add_argument('profile',nargs='?',default='smoke',
                       choices=['smoke','paper'] if name=='pso' else ['smoke','pilot','paper'])
        if name=='parallel':
            p.add_argument('--max-p',type=int,default=4,choices=[1,2,4,8,16,32,64])
            p.add_argument('--dense',action='store_true')
            p.add_argument('--plan',action='store_true')
            p.add_argument('--bind',action='store_true')
            p.add_argument('--schedule',choices=['dynamic','static'],default='dynamic')
        if name=='pso':
            p.add_argument('--suite',nargs='+',choices=['inverse','native','bbob','cec'])
    sub.add_parser('plots',help='II · rigenera grafici da una campagna conclusa').add_argument('folder')
    a = parser.parse_args()
    if a.study=='plots':
        run(PY,'study2/analyze.py',a.folder)
        return
    base = Path('results')/a.study/a.profile
    if a.study=='parallel':
        folder = base/(f'p{a.max_p}_{a.schedule}'+('_dense' if a.dense else '')+('_bind' if a.bind else ''))
        cmd = [PY,'study2/run.py',a.profile,folder,'--max-p',str(a.max_p),'--schedule',a.schedule]
        for flag in ['dense','bind','plan']:
            if getattr(a,flag):
                cmd.append('--'+flag)
        if a.plan:
            run(*cmd)
            return
        build(True)
        run(*cmd)
        run(PY,'study2/analyze.py',folder)
        print('Figure:', folder/'plots')
        return
    build(False)
    if a.study=='dt':
        for stage in ['dt','figures']:
            run(PY,'-m','publication_tools.publication',stage,'--profile',a.profile,'--output',base)
        for stage in ['screen','ablation']:
            run(PY,'-m','publication_tools.study3',stage,'--profile',
                'smoke' if a.profile=='smoke' else 'pilot','--output',base/'adaptation')
    else:
        suites = a.suite or (['inverse','native'] if a.profile=='smoke' else ['inverse','native','bbob','cec'])
        run(PY,'-m','publication_tools.study3_competition','paper','--profile',
            'main' if a.profile=='paper' else 'smoke','--output',base,'--paper-suite',*suites)
    print('Risultati:',base)


if __name__=='__main__':
    try:
        main()
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
    except FileNotFoundError as error:
        sys.exit(f'Comando o file mancante: {error.filename}. Consultare README.md.')
