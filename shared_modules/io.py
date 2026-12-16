import json 
import os 
from pathlib import Path

def safe_makedir(filepath: str) -> None: 
    directory = Path(filepath).parent
    os.makedirs(directory, exist_ok=True)

def list2txt(items: list[str], filepath: str) -> None:
    safe_makedir(filepath)
    with open(filepath, "w", encoding="utf-8") as f:
        f.write("\n".join(items))

def txt2list(filepath: str) -> list[str]:
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            return [line.rstrip("\n") for line in f]
    except: 
        print(filepath + " not found!")
        return None

def list2csv(list_to_save, save_path): 
    safe_makedir(save_path)
    with open(save_path, "w") as f: 
        f.write("id,text\n")
        for i, line in enumerate(list_to_save): 
            if i == len(list_to_save) - 1: 
                f.write(f"{i},{line}")
            else: 
                f.write(f"{i},{line}" + "\n")

def write_json(datapoints, save_path):
    safe_makedir(save_path)
    with open(save_path, "w") as f:
        for datapoint in datapoints:
            obj = {"message": datapoint}
            f.write(json.dumps(obj) + "\n")

def read_jsonl(file_path):
    objs = []
    with open(file_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            objs.append(json.loads(line)) 
    return objs