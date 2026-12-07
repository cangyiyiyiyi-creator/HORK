import fcntl
import json
import os
import subprocess
import sys
from common import HERE,ROOT,ARMS,write,freeze,verify

def main():
    lock=(HERE/'pipeline.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    def state(stage,**extra):write(HERE/'STATUS.json',{'stage':stage,'pid':os.getpid(),**extra})
    def call(name,*args):subprocess.run([sys.executable,'-u',str(HERE/name),*args],cwd=ROOT,check=True)
    try:
        state('selftest');call('selftest.py');freeze();verify()
        status=json.loads((HERE.parent/'q1_gca_cams_s0_v1_20261019/STATUS.json').read_text())
        if status['stage']!='complete':raise RuntimeError('GCA must complete before this GPU queue')
        state('prepare_current_value_free_kernel_inputs');call('data.py')
        for arm in ARMS:state('training',arm=arm);call('train.py','--arm',arm)
        state('reporting');call('report.py')
        r=json.loads((HERE/'RESULT.json').read_text());state('complete',screen_pass=r['screen_pass'])
    except Exception as e:
        state('stopped',error=str(e));raise

if __name__=='__main__':main()
