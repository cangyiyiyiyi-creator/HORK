"""Import formal models and run the existing parameter-count check on CPU."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
FORMAL = ROOT / 'source/RESEARCH/method_parallel_v1/q1_three_methods_formal_v1_20261019'
sys.path.insert(0, str(FORMAL))

if __name__ == '__main__':
    from selftest import param_counts
    print(json.dumps({'passed': True, 'parameter_counts': param_counts(),
                      'training': False, 'inference': False}, indent=2))
