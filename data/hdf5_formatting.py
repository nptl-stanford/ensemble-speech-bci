"""Convert Brain-to-Text 2024 MAT files to competition and padded bilateral HDF5.

Run python data/hdf5_formatting.py /path/to/t12 after unzip_and_select_chans.py.
Requires NumPy, SciPy, h5py and g2p_en. Hidden test labels get blank text lines.
"""
import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
from scipy.io import loadmat

DATA = Path(__file__).resolve().parent
sys.path.insert(0, str(DATA.parent))
from shared_modules.edit_distance import get_phonemes, phone2id

SPLITS = {"train": "train", "test": "val", "competitionHoldOut": "test"}


def read_session(root, filename):
    trials = []
    numbers = Counter()
    for folder, split in SPLITS.items():
        path = root / folder / filename
        if not path.exists():
            continue
        keys = ["tx1", "spikePow", "blockIdx", "sentenceText"]
        mat = loadmat(path, variable_names=keys)
        if len({mat[k].size for k in keys}) != 1 or not mat["tx1"].size:
            raise ValueError(f"Inconsistent trial counts in {path}")
        for tx, sbp, block, text in zip(*(mat[k].flat for k in keys)):
            if min(tx.shape[1], sbp.shape[1]) < 128:
                raise ValueError(f"Expected at least 128 TX and SBP channels in {path}")
            x = np.concatenate([tx[:, :128], sbp[:, :128]], axis=1, dtype=np.float32)
            trials.append((split, block, numbers[block], text, x))
            numbers[block] += 1
    return trials


def write_trial(file, features, block, number, text, phones, session):
    g = file.create_group(f"trial_{len(file):04d}")
    g.create_dataset("input_features", data=features, compression="lzf")
    g.attrs.update(session=session, block_num=block, trial_num=number, n_time_steps=len(features))
    if phones:  # Competition holdout trials have no public targets.
        g.attrs.update(sentence_label=text.strip(), seq_len=len(phones))
        labels = {"transcription": list(map(ord, text)), "seq_class_ids": [phone2id(p) + 1 for p in phones]}
        for key, values in labels.items():
            padded = np.zeros(500, dtype=np.int32)
            padded[:len(values)] = values
            g.create_dataset(key, data=padded, compression="lzf")


def convert_session(trials, day, output, totals):
    competition = output / "t12_competition" / day
    bilateral = output / "t12" / day
    raw = [row[-1] for row in trials]
    blocks = defaultdict(list)
    for _, block, _, _, x in trials:
        blocks[block].append(x)
    stats = {}
    for block, arrays in blocks.items():
        samples = np.concatenate(arrays)
        stats[block] = samples.mean(0), samples.std(0)

    competition.mkdir(parents=True)
    bilateral.mkdir(parents=True)
    for split in SPLITS.values():
        indices = [i for i, row in enumerate(trials) if row[0] == split]
        if not indices:
            continue
        name = f"data_{split}.hdf5"
        lines = {"transcriptions": [], "phonemes": []}
        with h5py.File(competition / name, "w") as original, h5py.File(bilateral / name, "w") as padded:
            for i in indices:
                _, block, number, text, x = trials[i]
                label = "" if text.strip() == "HELD OUT" else text.strip()
                phones = get_phonemes(label)[1] if label else []
                lines["transcriptions"].append(label)
                lines["phonemes"].append(" ".join(phones))

                # The standalone competition decoder used whole-block statistics.
                mean, std = stats[block]
                z = (x - mean) / (std + 1e-8)
                write_trial(original, z, block, number, text, phones, day)

                # The bilateral decoder used the current and up to 19 preceding trials.
                window = np.concatenate(raw[max(0, i - 19):i + 1])
                wide = np.zeros((len(x), 768), dtype=np.float32)
                rolling = (x - window.mean(0)) / np.maximum(window.std(0), 1e-8)
                wide[:, :128], wide[:, 384:512] = rolling[:, :128], rolling[:, 128:]
                write_trial(padded, wide, block, number, text, phones, [day] * len(indices))

        for field, rows in lines.items():
            filename = f"{split}_{field}.txt"
            content = "".join(row + "\n" for row in rows)
            (competition / filename).write_text(content, encoding="utf-8")
            (bilateral / filename).write_text(content, encoding="utf-8")
            totals[filename].append(content)


def convert(root):
    sessions = sorted((root / "train").glob("*.mat"))
    if not sessions:
        raise FileNotFoundError(f"Expected session .mat files in {root / 'train'}")
    totals = defaultdict(list)
    with TemporaryDirectory(dir=DATA) as tmp:
        output = Path(tmp)
        for path in sessions:
            print(f"Converting {path.stem}", flush=True)
            convert_session(read_session(root, path.name), path.stem, output, totals)
        for filename, parts in totals.items():
            (output / "t12_competition" / filename).write_text("".join(parts), encoding="utf-8")
        # Merge only the generated files. Preserve the bilateral sessions and their labels.
        for path in list(output.rglob("*")):
            if path.is_file():
                dest = DATA / path.relative_to(output)
                dest.parent.mkdir(parents=True, exist_ok=True)
                path.replace(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="T12 directory containing train/, test/ and competitionHoldOut/")
    convert(parser.parse_args().directory)
