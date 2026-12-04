from pathlib import Path
import argparse, json
from .benchmark import generate, run_benchmark
from .research import run_research

def main() -> None:
    p=argparse.ArgumentParser(); p.add_argument("--output",type=Path,default=Path("data/generated")); p.add_argument("--fresh-output",type=Path,default=Path("data/generated_fresh")); p.add_argument("--patches",type=int,default=30); p.add_argument("--mode",choices=("research","baseline"),default="baseline"); a=p.parse_args()
    if a.mode == "baseline": print(json.dumps(generate(a.output,a.patches),indent=2)); print(json.dumps(run_benchmark(a.output),indent=2,default=str))
    else: print(json.dumps(run_research(a.output,a.fresh_output,a.patches),indent=2,default=str))

if __name__ == "__main__": main()
