"""Independent full-vocabulary functional check for native/custom graph benchmarks.

Reuses the existing teacher-forced and short-decode observer. CPU logits copies
are confined to these separate processes; this script never produces timings.
"""
import argparse
import importlib.util
import os
from pathlib import Path
import sys
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--implementation',choices=('native','custom'),required=True)
    args,remaining=parser.parse_known_args()
    import torch
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    os.environ['NATIVE_GRAPH_BENCH_BACKEND']=args.implementation
    from benchmarks.compare_native_graph import configure
    configure(args.implementation)
    location=ROOT/'checks/validate_vllm_moe_logits.py'
    spec=importlib.util.spec_from_file_location('native_graph_logits_harness',location)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.argv=[str(location),'--backend','simple','--mode','graph',*remaining]
    module.main()


if __name__=='__main__':
    try:main()
    except Exception:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
