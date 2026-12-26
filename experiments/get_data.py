"""Downloads the datasets for the CPU experiments into experiments/data, about 74 MB.

MNIST: 70,000 handwritten digits, 28 x 28 pixels, by Yann LeCun, Corinna Cortes and Christopher Burges.
Fashion-MNIST: 70,000 photos of clothes, 28 x 28 pixels, by Zalando Research (MIT).
Free Spoken Digit Dataset: 3,000 recordings of six people saying 0 to 9, by Zohar Jackson and others (CC BY-SA 4.0).
"""
import gzip, io, pathlib, re, tarfile, urllib.request

here = pathlib.Path(__file__).parent / "data"
(here / "speech").mkdir(parents=True, exist_ok=True)

SOURCES = {
    "mnist": "https://ossci-datasets.s3.amazonaws.com/mnist",
    ".": "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion",
}
for folder, source in SOURCES.items():
    (here / folder).mkdir(exist_ok=True)
    for name in ("train-images-idx3-ubyte", "train-labels-idx1-ubyte", "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte"):
        if not (here / folder / name).exists():
            (here / folder / name).write_bytes(gzip.decompress(urllib.request.urlopen(f"{source}/{name}.gz").read()))
            print(folder, name)

if len(list((here / "speech").glob("*.wav"))) < 3000:
    url = "https://codeload.github.com/Jakobovski/free-spoken-digit-dataset/tar.gz/refs/heads/master"
    with tarfile.open(fileobj=io.BytesIO(urllib.request.urlopen(url).read())) as pack:
        for item in pack:
            # Only the recordings, by their bare names.
            name = item.name.split("/")[-1]
            if item.isfile() and "/recordings/" in item.name and re.fullmatch(r"\d_[a-z]+_\d+\.wav", name):
                (here / "speech" / name).write_bytes(pack.extractfile(item).read())
    print("speech")
