from inference.inference_main import *

parser = argparse.ArgumentParser(description="")
parser.add_argument("--participant", type=str, help="Path to args yaml file")
parser.add_argument("--save_dir", type=str, help="Seed")
parser.add_argument("--split", type=str)
parser.add_argument("--start", type=int, help="Seed", default=1)
parser.add_argument("--end", type=int, help="Seed", default=101)
args = parser.parse_args()

acoustic_scales = {
    "t12": 0.5, 
    "t15": 0.325,
    "t16": 0.25,
    "t12_all": 0.5
}
blank_penalties = {
    "t12": 7.0, 
    "t15": 90.0,
    "t16": 6.0,
    "t12_all": 7.0 
}

lm = LanguageModel(
    lm_cfg={
        "model_path": "/scratch/users/sean777/speech_5gram/lang_test",
        "acoustic_scale": acoustic_scales[args.participant],
        "beam": 18.0,
        "nbest": 100,
        "max_active": 7000, 
        "min_active": 200,
        "lattice_beam": 8.0, 
        "length_penalty": 0.0, 
        "ctc_blank_skip_threshold": 1.0
    },
    rescore_cfg={
        "model_name": "facebook/opt-6.7b",
        "cache_dir": "/scratch/users/sean777/huggingface",
        "device": "cuda",
        "load_in_8bit": False
    }
)

lm.load_ngram()

for seed in range(args.start, args.end):
    os.makedirs(f"{args.save_dir}/{args.split}/ngram", exist_ok=True)

    try:
        with open(f"{args.save_dir}/{args.split}/logits/seed_{seed}.pkl", "rb") as f: 
            out = pickle.load(f)

        print(f"Starting n-gram inference, loaded from {args.save_dir}/{args.split}/logits/seed_{seed}.pkl")
        nbest_predictions, nbest_predictions_augmented = lm.ngram_inference(
            out, 
            blank_penalty=blank_penalties[args.participant],
            augment_nbest_predictions=True
        )
        print(f"Finished n-gram inference, saving to {args.save_dir}/{args.split}/ngram/seed_{seed}")
        with open(f"{args.save_dir}/{args.split}/ngram/seed_{seed}_unaugmented.pkl", "wb") as f: 
            pickle.dump(nbest_predictions, f)

        with open(f"{args.save_dir}/{args.split}/ngram/seed_{seed}.pkl", "wb") as f: 
            pickle.dump(nbest_predictions_augmented, f)
    except: 
        continue 