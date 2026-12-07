"""Small queue status writer; per-run progress remains the source of truth."""
import argparse
from datetime import datetime, timezone
from bridge import HERE, run_dir, load, write


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('phase')
    args=parser.parse_args()
    runs={}
    for seed in (0,1,2):
        path=run_dir('varnet_bilin_no2',seed)
        if (path/'manifest.json').exists():
            m=load(path/'manifest.json')
            runs[str(seed)]={k:m[k] for k in ('actual_steps','actual_updates','selected_step',
                                             'macro_mae','clipped_updates','seconds')}
            runs[str(seed)]['status']='complete'
        elif (path/'FAILURE.json').exists():
            runs[str(seed)]=dict(status='failed',detail=load(path/'FAILURE.json'))
        elif (path/'progress.json').exists():
            runs[str(seed)]=dict(status='running_or_interrupted',**load(path/'progress.json'))
        else:
            runs[str(seed)]=dict(status='not_started')
    write(HERE/'STATUS.json',dict(phase=args.phase,utc=datetime.now(timezone.utc).isoformat(),runs=runs))


if __name__=='__main__':
    main()
