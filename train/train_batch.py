from omegaconf import OmegaConf
import argparse
import sys
from train.trainer import BrainToTextDecoder_Trainer

parser = argparse.ArgumentParser(description="")
parser.add_argument("--args", type=str, help="Path to args yaml file")
parser.add_argument("--seed", type=int, help="Seed")
parser.add_argument("--finetune", action="store_true")

args = parser.parse_args()
model_args = OmegaConf.load(args.args)

model_args.seed = args.seed
model_args.output_dir += f"/seed_{args.seed}"
model_args.checkpoint_dir = model_args.output_dir + "/checkpoint"

if args.finetune:
    model_args.init_from_checkpoint_path += f"/seed_{args.seed}/checkpoint"

trainer = BrainToTextDecoder_Trainer(model_args)
metrics = trainer.train()