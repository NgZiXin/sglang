"""Six paired prompts, one dense trajectory per prompt and seed."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np

from analyze import analyze, write
from findings import collect, aggregate

HERE = Path(__file__).resolve().parent
SEEDS = (42, 123)
ORIGINAL = "de4975e85ca494a6e4c22bde545c67a6abcede220b4e0e6579ec6b137be351b5"


def cases(path):
    with path.open(encoding="utf-8") as f:
        pairs = list(csv.reader(f,delimiter="\t"))
    if (len(pairs)!=6 or len({key for key,_ in pairs})!=6 or
            len({p for _,p in pairs})!=6 or
            any(not key.isidentifier() or not p.strip() for key,p in pairs)):
        raise ValueError("Expected six distinct prompt names and texts")
    return [(key,seed,prompt) for key,prompt in pairs for seed in SEEDS]


def find_original(parent):
    override = os.getenv("HORSE_ARCHIVE")
    choices = [Path(override)] if override else [
        parent/"measurements.npz", *sorted(parent.glob("*/measurements.npz"))]
    for path in choices:
        if not path.is_file() or path.stat().st_size!=268634060:
            continue
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda:f.read(1<<20),b""):
                h.update(chunk)
        if h.hexdigest()==ORIGINAL:
            return path
    if override:
        raise ValueError("HORSE_ARCHIVE does not match the original horse/42 archive")


def validate(path,prompt,seed):
    with np.load(path,allow_pickle=False) as z:
        if (str(z["prompt"])!=prompt or int(z["seed"])!=seed or float(z["guidance"])!=6
                or tuple(z["grid"])!=(21,30,52) or z["sigmas"].shape!=(50,)):
            raise ValueError(f"Unexpected case metadata in {path}")
        return z["sigmas"]


def launch(folder,prompt,seed):
    env = dict(os.environ, TOKEN_RUN=str(folder), PROMPT=prompt, SEED=str(seed))
    subprocess.run(["bash",str(HERE/"capture_case.sh")],env=env,check=True)


def run(root,generate=False):
    root = root.resolve()
    manifest = root/"prompts.tsv"
    if generate and not manifest.exists():
        shutil.copyfile(HERE/"prompts.tsv",manifest)
    jobs = cases(manifest)
    completed, runs, windows, features = [],[],[],{}
    sigmas = None
    for i,(key,seed,prompt) in enumerate(jobs,1):
        folder = root/key/str(seed)
        path = folder/"measurements.npz"
        print(f"[{i}/12] {key} seed {seed}",flush=True)
        source = "existing"
        if not path.exists():
            if not generate:
                raise FileNotFoundError(path)
            folder.mkdir(parents=True,exist_ok=True)
            original = find_original(root.parent) if (key,seed)==("horse",42) else None
            if original:
                validate(original,prompt,seed)
                print("Reusing",original,flush=True)
                for file in ("video.mp4","seed.txt","prompt.txt","perf.json","run.log"):
                    if (original.parent/file).is_file():
                        shutil.copyfile(original.parent/file,folder/file)
                tmp = folder/"import.partial.npz"
                shutil.copyfile(original,tmp)
                tmp.replace(path)
                source = "original"
            else:
                launch(folder,prompt,seed)
                source = "generated"
        sigma = validate(path,prompt,seed)
        if sigmas is not None and not np.allclose(sigma,sigmas,rtol=1e-6,atol=1e-8):
            raise ValueError(f"Scheduler mismatch in {folder}")
        sigmas = sigma
        analyze(path)
        case, fixed, data = collect(folder/"analysis",key,seed,sigma)
        runs.append(case)
        windows.extend(fixed)
        features[key,seed] = data
        completed.append(dict(prompt_id=key,seed=seed,prompt=prompt,source=source))
        write(root/"runs.csv",completed)
        write(root/"per_run.csv",runs)
        write(root/"intervals.csv",windows)
    aggregate(root,runs,windows,features)
    print("Completed all 12 cases in",root,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--generate",action="store_true",help="Capture missing cases on the cluster")
    args = parser.parse_args()
    run(args.folder,args.generate)
