import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

def unzip(archive, destination):
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            path = Path(member.name)
            if member.isfile() and not path.is_absolute() and ".." not in path.parts:
                tar.extract(member, destination)

def select_channels(folder, channels):
    for path in folder.glob("*/data_*.hdf5"):
        with h5py.File(path, "r+") as f:
            for trial in f.values():
                for key in ("input_features", "unnormalized_input_features"):
                    features = trial[key]
                    assert features.shape[1] % 2 == 0
                    width = features.shape[1] // 2
                    values = features[()][:, np.r_[channels, channels + width]]  # TX, then SBP
                    features.resize(values.shape)
                    features[:] = values


if __name__ == "__main__":
    data = Path(__file__).resolve().parent
    for name, channels in {"t12": np.r_[0:128, 256:512], "t16": np.arange(64, 128)}.items():
        archive = data / f"neuralData_{name}.tar.gz"
        if archive.exists() and not (data / name).exists():
            print(f"Preparing {name}...")
            with TemporaryDirectory(dir=data) as tmp:
                unzip(archive, tmp)
                folder = Path(tmp) / name
                select_channels(folder, channels)
                folder.rename(data / name)
