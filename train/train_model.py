from omegaconf import OmegaConf
import argparse
from train.trainer import BrainToTextDecoder_Trainer

parser = argparse.ArgumentParser(
    prog="train_model", 
    description="Trains brain-to-text model"
)
parser.add_argument('--args')
args = parser.parse_args()

# train an rnn
args = OmegaConf.load(args.args)

trainer = BrainToTextDecoder_Trainer(args)
metrics = trainer.train()