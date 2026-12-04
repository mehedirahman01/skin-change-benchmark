from pathlib import Path
import argparse, json
from .benchmark import generate, run_benchmark

def main() -> None:
    p=argparse.ArgumentParser(); p.add_argument("--output",type=Path,default=Path("data/generated")); p.add_argument("--patches",type=int,default=30); a=p.parse_args()
    print(json.dumps(generate(a.output,a.patches),indent=2)); print(json.dumps(run_benchmark(a.output),indent=2,default=str))

if __name__ == "__main__": main()
