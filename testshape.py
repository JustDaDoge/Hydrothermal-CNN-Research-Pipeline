from pathlib import Path
import numpy as np

def testShape(path):

    folder = Path(path)

    folder = sorted(
        folder.glob("*.npy")
    )

    for file in folder[:10]:
        data = np.load(file)
        print(data.shape)
def testinSARshape(path):
    data = np.load(path)
    print(data.shape)

if __name__ == "__main__":
    print(np.load(Path("landsat_value_processed_sc") / "sample_0.npy").shape)
