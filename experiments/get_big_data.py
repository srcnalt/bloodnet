"""Downloads and prepares the data for the two bigger experiments, about 2.5 GB, and 7 GB more on disk
once it's unpacked. Needs Pillow and Python 3.12.

    python experiments/get_big_data.py [folder that already holds words.tar.gz and things.tgz]

Speech Commands v2: 105,829 recordings of 35 words by 2,618 people, by Pete Warden at Google (CC BY 4.0).
Imagenette: 13,394 colour photos of 10 kinds of things, by fast.ai, from ImageNet. The photos belong to
their photographers, and ImageNet allows only non-commercial research and teaching.
"""
import pathlib, sys, tarfile, urllib.request
from concurrent.futures import ProcessPoolExecutor

from PIL import Image  # pip install pillow

here = pathlib.Path(__file__).parent / "data"
WORDS = "https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
THINGS = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz"
# What the folders of Imagenette hold, in order.
KINDS = ["n01440764", "n02102040", "n02979186", "n03000684", "n03028079", "n03394916", "n03417042", "n03425413", "n03445777", "n03888257"]
SIDE = 160


def fetch(url, name):
    file = (pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else here) / name
    if not file.exists():
        print("downloading", url)
        part = file.with_name(name + ".part")
        urllib.request.urlretrieve(url, part)
        part.replace(file)  # only a complete download gets the real name
    return file


def whole(name):
    """Opens a file that only gets its real name once it's complete."""
    return Whole(here / name)


class Whole:
    def __init__(self, file):
        self.file, self.part = file, file.with_name(file.name + ".part")

    def __enter__(self):
        self.out = open(self.part, "wb")
        return self.out

    def __exit__(self, wrong, *_):
        self.out.close()
        if not wrong:
            self.part.replace(self.file)


def words():
    """One file per part: a byte for the word, then a second of 16-bit samples at 16,000 a second."""
    if all((here / f"words-{part}.bin").exists() for part in ("train", "held", "test")):
        return
    clips, lists = {}, {}
    with tarfile.open(fetch(WORDS, "words.tar.gz")) as pack:
        for item in pack:
            name = item.name.removeprefix("./")
            if name.endswith("_list.txt"):
                lists[name] = set(pack.extractfile(item).read().decode().split())
            elif name.endswith(".wav") and not name.startswith("_"):
                clips[name] = pack.extractfile(item).read()
    names = sorted({name.split("/")[0] for name in clips})
    (here / "words.txt").write_text("\n".join(names))
    # The dataset's own split: nobody in the test part is in the training part.
    test, held = lists["testing_list.txt"], lists["validation_list.txt"]
    people = lambda part: {name.split("/")[1].split("_")[0] for name in part}
    train = [name for name in sorted(clips) if name not in test and name not in held]
    assert not people(train) & people(test)
    for part, chosen in (("train", train), ("held", sorted(held)), ("test", sorted(test))):
        with whole(f"words-{part}.bin") as out:
            for name in chosen:
                wav = clips[name]
                at = wav.index(b"data") + 8
                sound = wav[at:at + 32000]
                out.write(bytes([names.index(name.split("/")[0])]) + sound + bytes(32000 - len(sound)))
        print(part, len(chosen), "recordings by", len(people(chosen)), "people")


def shrink(job):
    file, kind = job
    photo = Image.open(file).convert("RGB")
    side = min(photo.size)
    left, top = (photo.width - side) // 2, (photo.height - side) // 2
    photo = photo.resize((SIDE, SIDE), Image.LANCZOS, (left, top, left + side, top + side))
    return bytes([kind]) + photo.tobytes()


def things():
    """One file per part: a byte for the kind, then 160 x 160 pixels of red, green and blue."""
    if all((here / f"things-{part}.bin").exists() for part in ("train", "val")):
        return
    with tarfile.open(fetch(THINGS, "things.tgz")) as pack:
        pack.extractall(here, filter="data")
    top = here / "imagenette2-160"
    for part in ("train", "val"):
        jobs = [(f, k) for k, kind in enumerate(KINDS) for f in sorted((top / part / kind).glob("*.JPEG"))]
        with ProcessPoolExecutor(6) as pool, whole(f"things-{part}.bin") as out:
            for row in pool.map(shrink, jobs, chunksize=64):
                out.write(row)
        print(part, len(jobs), "photos")


if __name__ == "__main__":
    here.mkdir(exist_ok=True)
    things()
    words()
