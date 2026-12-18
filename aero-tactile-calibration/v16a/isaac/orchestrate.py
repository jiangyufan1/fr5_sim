from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os,sys,subprocess,time
A=Path(__file__).resolve().parents[1]
def job(task):
    i,mode=task
    key=f'{i:02}_{mode}'
    if (A/f'isaac/raw/{key}.npz').is_file() and (mode!='ref' or (A/f'isaac/raw/{i:02}_restore.npz').is_file()):return True
    start=time.monotonic()
    with open(A/f'logs/kit/{key}.log','a') as f:
        r=subprocess.run([sys.executable,'-Bu',str(A/'isaac/run.py'),str(i),mode],
          cwd=A.parent/'source/FR5_Aero/rl',stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
    ok=r.returncode==0 and (A/f'isaac/raw/{key}.npz').is_file()
    print(time.ctime(),key,'ok',ok,round(time.monotonic()-start,2))
    return ok
(A/'logs/kit').mkdir(parents=True, exist_ok=True)
(A/'isaac/raw').mkdir(exist_ok=True)
with ThreadPoolExecutor(int(os.environ.get('ISAAC_JOBS','1'))) as ex:
    for batch in sys.argv[1:]:
        print(time.ctime(),'launching',batch)
        if not all(list(ex.map(job,[(i,m) for i in range(1,9) for m in batch.split(',')]))):sys.exit(1)
