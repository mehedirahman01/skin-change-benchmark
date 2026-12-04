from pathlib import Path
import argparse, json
from .benchmark import generate, run_benchmark
from .research import run_research
from .muct import run_muct, run_muct_comparison, run_muct_diagnostic
from .spot import run_spot_benchmark
from .real_spot import run_real_spot_benchmark

def main() -> None:
    p=argparse.ArgumentParser(); p.add_argument("--output",type=Path,default=Path("data/generated")); p.add_argument("--fresh-output",type=Path,default=Path("data/generated_fresh")); p.add_argument("--patches",type=int,default=30); p.add_argument("--mode",choices=("research","baseline","muct","muct-diagnostic","muct-comparison","spot","real-spot"),default="baseline"); p.add_argument("--muct-root",type=Path,default=Path("data/muct_raw")); p.add_argument("--synthetic-report",type=Path,default=Path("data/research_current/results/research_report.json")); p.add_argument("--face-landmarker-model",type=Path,default=Path("data/models/face_landmarker.task")); a=p.parse_args()
    if a.mode == "baseline": print(json.dumps(generate(a.output,a.patches),indent=2)); print(json.dumps(run_benchmark(a.output),indent=2,default=str))
    elif a.mode == "research": print(json.dumps(run_research(a.output,a.fresh_output,a.patches),indent=2,default=str))
    elif a.mode == "muct": print(json.dumps(run_muct(a.muct_root,a.output,a.synthetic_report),indent=2,default=str))
    elif a.mode == "muct-diagnostic": print(json.dumps(run_muct_diagnostic(a.muct_root,a.output,a.synthetic_report),indent=2,default=str))
    elif a.mode == "muct-comparison": print(json.dumps(run_muct_comparison(a.muct_root,a.output,a.synthetic_report),indent=2,default=str))
    elif a.mode == "spot": print(json.dumps(run_spot_benchmark(a.muct_root,a.output),indent=2,default=str))
    else: print(json.dumps(run_real_spot_benchmark(a.muct_root,a.face_landmarker_model,a.output),indent=2,default=str))

if __name__ == "__main__": main()
