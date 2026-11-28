"""Download the original MovieLens 100K files for local research use.

The dataset's README contains its terms. Dataset bytes are intentionally not
bundled with this code. Source: https://grouplens.org/datasets/movielens/100k/
"""
from pathlib import Path
from urllib.request import urlopen
import argparse
import io
import zipfile


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="data/ml-100k")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True,exist_ok=True)
    with urlopen("https://files.grouplens.org/datasets/movielens/ml-100k.zip",timeout=60) as response:
        payload = response.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        for name in ["u.data","README"]:
            (out/name).write_bytes(archive.read("ml-100k/"+name))
    print(f"Saved {out/'u.data'} and the original dataset README")


if __name__ == "__main__": main()
