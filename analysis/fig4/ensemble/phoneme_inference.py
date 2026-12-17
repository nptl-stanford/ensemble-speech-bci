import sys
sys.path.append("../../..")
from inference.inference_main import *
from shared_modules.io import *

parser = argparse.ArgumentParser(description="")
parser.add_argument("--model_dir", type=str, help="Path to args yaml file")
parser.add_argument("--data_dir", type=str, help="Path to args yaml file")
parser.add_argument("--save_dir", type=str, help="Seed")
parser.add_argument("--start", type=int, help="Seed", default=1)
parser.add_argument("--end", type=int, help="Seed", default=101)
args = parser.parse_args()

data = {}

for j, seed in enumerate(range(args.start, args.end)):
    model = PhonemeDecoder(f"{args.model_dir}/seed_{seed}")

    for split in ["val", "test"]: 
        sessions = [s[0] for s in model.args['dataset']['sessions'] if f"data_{split}.hdf5" in os.listdir(f"{args.data_dir}/{s[0]}") and s[1]]
        if j == 0: 
            data_split, _ = model.load_data(
                filename=split, 
                sessions=sessions,
                data_dir=args.data_dir
            )
            data[split] = data_split

        os.makedirs(f"{args.save_dir}/{split}/phonemes", exist_ok=True)
        os.makedirs(f"{args.save_dir}/{split}/logits", exist_ok=True)

        out = model.inference(data[split])
        with open(f"{args.save_dir}/{split}/logits/seed_{seed}.pkl", "wb") as f: 
            pickle.dump(out, f)
        print(f"Saved logits to {args.save_dir}/{split}/logits/seed_{seed}.pkl")
        
        phonemes = model.generate_best_phonemes(out, blank_penalty=np.exp(1)) 

        sessions = list(phonemes.keys())
        sessions.sort()
        
        phonemes_to_save = []
        for k in sessions: 
            phonemes_to_save.extend(phonemes[k])

        list2txt(phonemes_to_save, f"{args.save_dir}/{split}/phonemes/seed_{seed}.txt")
        print(f"Saved phonemes to {args.save_dir}/{split}/phonemes/seed_{seed}.txt")
        