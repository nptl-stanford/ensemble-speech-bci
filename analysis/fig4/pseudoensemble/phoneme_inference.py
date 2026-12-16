
from inference.inference_main import *
import random
from shared_modules.io import list2txt

parser = argparse.ArgumentParser(description="")
parser.add_argument("--model_dir", type=str, help="Path to args yaml file")
parser.add_argument("--data_dir", type=str, help="Path to args yaml file")
parser.add_argument("--save_dir", type=str, help="Seed")
parser.add_argument("--participant", type=str, help="Seed")
parser.add_argument("--start", type=int, default=1)
parser.add_argument("--end", type=int, default=51)
parser.add_argument("--split", choices=["test", "val"], default=None)
parser.add_argument("--variable-strength", action="store_true")
args = parser.parse_args()

perturbation_parameters = {
    "t15": {
        "input_dropout": 0.5,
        "white_noise": 1.1,
    },
    "t12": {
        "input_dropout": 0.2,
        "white_noise": 0.4,
    },
    "t12_all": {
        "input_dropout": 0.4,
        "white_noise": 0.8,
    },
    "t16": {
        "input_dropout": 0.4,
        "white_noise": 0.8
    }
}

if args.variable_strength:
    perturbation_parameters = {
        "t15": {
            "white_noise": {
                't15.2023.08.13': 0.3,
                't15.2023.08.18': 0.7,
                't15.2023.08.20': 1.3,
                't15.2023.08.25': 1.1,
                't15.2023.08.27': 1.2,
                't15.2023.09.01': 1.0,
                't15.2023.09.03': 1.0,
                't15.2023.09.24': 0.8,
                't15.2023.09.29': 1.5,
                't15.2023.10.01': 1.1,
                't15.2023.10.06': 1.3,
                't15.2023.10.08': 0.7,
                't15.2023.10.13': 1.2,
                't15.2023.10.15': 1.2,
                't15.2023.10.20': 0.3,
                't15.2023.10.22': 1.4,
                't15.2023.11.03': 0.9,
                't15.2023.11.04': 0.3,
                't15.2023.11.17': 0.3,
                't15.2023.11.19': 0.3,
                't15.2023.11.26': 0.9,
                't15.2023.12.03': 0.8,
                't15.2023.12.08': 1.5,
                't15.2023.12.10': 0.3,
                't15.2023.12.17': 0.8,
                't15.2023.12.29': 0.8,
                't15.2024.02.25': 1.3,
                't15.2024.03.08': 1.1,
                't15.2024.03.15': 0.7,
                't15.2024.03.17': 0.3,
                't15.2024.05.10': 1.2,
                't15.2024.06.14': 0.9,
                't15.2024.07.19': 1.3,
                't15.2024.07.21': 1.1,
                't15.2024.07.28': 1.4,
                't15.2025.01.10': 1.3,
                't15.2025.01.12': 0.6,
                't15.2025.03.14': 1.4,
                't15.2025.03.16': 0.8,
                't15.2025.03.30': 1.0,
                't15.2025.04.13': 0.8
            }
        },
        "t12": {
            "white_noise": {
                't12.2022.04.28': 0.3,
                't12.2022.05.05': 0.9,
                't12.2022.05.17': 0.5,
                't12.2022.05.19': 0.4,
                't12.2022.05.24': 0.5,
                't12.2022.05.26': 0.6,
                't12.2022.06.02': 0.6,
                't12.2022.06.07': 0.4,
                't12.2022.06.14': 0.6,
                't12.2022.06.16': 0.4,
                't12.2022.06.21': 0.3,
                't12.2022.06.23': 0.3,
                't12.2022.06.28': 0.3,
                't12.2022.07.05': 0.6,
                't12.2022.07.14': 0.3,
                't12.2022.07.21': 0.7,
                't12.2022.07.27': 0.5,
                't12.2022.07.29': 0.3,
                't12.2022.08.02': 0.4,
                't12.2022.08.11': 0.4,
                't12.2022.08.13': 0.3,
                't12.2022.08.18': 0.5,
                't12.2022.08.23': 0.5,
                't12.2022.08.25': 0.3
            }
        },
        "t12_all": {
            "white_noise": {
                't12.2025.06.26': 0.9,
                't12.2025.07.15': 0.8,
                't12.2025.07.24': 0.9,
                't12.2025.07.31': 0.8,
                't12.2025.08.19': 0.7,
                't12.2025.08.26': 0.9,
                't12.2025.09.02': 0.6,
                't12.2025.09.11': 0.7,
                't12.2025.09.16': 0.8,
                't12.2025.09.18': 0.7,
                't12.2025.10.16': 0.8,
                't12.2025.10.21': 0.8,
                't12.2025.10.23': 0.5
            }
        },
        "t16": {
            "white_noise": {
                't16.2024.04.05': 0.8,
                't16.2024.04.12': 0.9,
                't16.2024.04.19': 0.9,
                't16.2024.04.26': 0.5,
                't16.2024.05.03': 0.7,
                't16.2024.05.10': 0.8,
                't16.2024.06.28': 0.7,
                't16.2024.07.12': 0.9,
                't16.2024.08.19': 0.9,
                't16.2024.09.09': 0.5,
                't16.2024.09.16': 0.3,
                't16.2024.09.18': 0.6,
                't16.2024.09.23': 0.6,
                't16.2024.10.02': 0.7,
                't16.2024.10.16': 0.8,
                't16.2024.10.23': 0.9,
                't16.2024.11.11': 0.9,
                't16.2024.11.15': 0.9,
                't16.2024.11.18': 0.8,
                't16.2024.11.27': 0.9,
                't16.2025.02.26': 0.4,
                't16.2025.04.21': 0.4,
                't16.2025.04.30': 0.5,
                't16.2025.05.05': 0.7,
                't16.2025.06.06': 0.9,
                't16.2025.06.13': 0.7,
                't16.2025.06.20': 0.5,
                't16.2025.07.25': 0.8
            }
        }
    }

data = {}

model = PhonemeDecoder(f"{args.model_dir}/seed_1")
splits = [args.split] if args.split is not None else ["test", "val"]

for split in splits: 
    sessions = [s[0] for s in model.args['dataset']['sessions'] if f"data_{split}.hdf5" in os.listdir(f"{args.data_dir}/{s[0]}") and s[1]]

    data_split, _ = model.load_data(
        filename=split, 
        sessions=sessions,
        data_dir=args.data_dir 
    )
    data[split] = data_split

    for method in perturbation_parameters[args.participant]: 
        save_method = "variable_noise" if args.variable_strength else method
        os.makedirs(f"{args.save_dir}/{save_method}/{split}/phonemes", exist_ok=True)
        os.makedirs(f"{args.save_dir}/{save_method}/{split}/logits", exist_ok=True)

        for seed in range(args.start, args.end):
            
            if seed % 10 == 0: 
                continue 

            p = perturbation_parameters[args.participant][method]

            print(f"Re-loading phoneme decoder for seed={10*int(seed / 10)+1}")
            model = PhonemeDecoder(f"{args.model_dir}/seed_{10*int(seed / 10)+1}")

            torch.manual_seed(seed)
            np.random.seed(seed)
            random.seed(seed)

            out = model.inference(
                data[split], 
                perturbation_type=method, 
                perturbation_level=p, 
                variable_strength=args.variable_strength,
                seed=seed
            )
            with open(f"{args.save_dir}/{save_method}/{split}/logits/seed_{seed}.pkl", "wb") as f: 
                pickle.dump(out, f)
            print(f"Saved logits to {args.save_dir}/{save_method}/{split}/logits/seed_{seed}.pkl")
    
            phonemes = model.generate_best_phonemes(out, blank_penalty=np.exp(1)) 

            sessions = list(phonemes.keys())
            sessions.sort()
    
            phonemes_to_save = []
            for k in sessions: 
                phonemes_to_save.extend(phonemes[k])

            list2txt(phonemes_to_save, f"{args.save_dir}/{save_method}/{split}/phonemes/seed_{seed}.txt")
            print(f"Saved phonemes to {args.save_dir}/{save_method}/{split}/phonemes/seed_{seed}.txt")