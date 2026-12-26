# Experiments

Reproducible training runs on public datasets.

| Program | Task | Test result |
|---|---|---|
| [`mnist.blood`](mnist.blood) | Image classification: MNIST, handwritten digits, 60,000 images at 28 x 28 | **99.4%** accuracy, 15 epochs |
| [`things.blood`](things.blood) | Image classification: Imagenette, 10 classes, 9,469 images at 160 x 160 | **94.1%** accuracy with six views per image, 92.6% with one, 200 epochs |
| [`words.blood`](words.blood) | Speech commands: 35 words, 84,843 recordings, 2,112 speakers | **96.0%** accuracy on 250 unseen speakers, 20 epochs |
| [`clothes.blood`](clothes.blood) | Image classification: Fashion-MNIST, 10 classes, 60,000 images at 28 x 28 | **90.4%** accuracy, 5 epochs |
| [`speech.blood`](speech.blood) | Spoken digits: 2,700 recordings, 6 speakers | **98.7%** accuracy on the same speakers, about **76%** on an unseen speaker |
| [`petals.blood`](petals.blood) | Regression: iris petal width | **1.2 mm** mean error (linear regression: 1.3 mm, predicting the mean: 6.4 mm) |

`writer.blood`, `digits.blood` and `flowers.blood` are smaller examples that use the files in [data](../data).

## Running them

Run all commands from the repository root. `mnist`, `clothes`, `speech` and `petals` train on the CPU (74 MB
download):

```sh
python experiments/get_data.py

blood build mnist.main --opt 3 -o mnist.exe
./mnist.exe experiments/data 15

blood build clothes.main --opt 3 -o clothes.exe
./clothes.exe experiments/data 5

blood build speech.main --opt 3 -o speech.exe
./speech.exe experiments/data 20

blood run petals.main
```

`things` and `words` need a GPU, Python 3.12 with Pillow, a 2.5 GB download, about 7 GB of disk space and 4 GB of free
memory:

```sh
python experiments/get_big_data.py

blood build things.main --opt 3 -o things.exe
./things.exe experiments/data 200

blood build words.main --opt 3 -o words.exe
./words.exe experiments/data 20 my-voice.wav      # the WAV file is optional
```

The optional recording is classified after training. Only its first second is used.

## Limitations

- **Spoken digits:** six speakers are too few to generalize. Holding one out gives 56% to 93%, 76% on average
  (`./speech.exe experiments/data 12 lucas`).
- **Imagenette:** about 130 of the 3,925 test images show the same scene as a training image, by our estimate. This is
  part of the dataset's own split and may raise accuracy by about half a point.
- **Model selection:** the Imagenette settings were chosen on every 7th training image, and the MNIST settings on 6,000
  training images, all held out for that purpose.

## Datasets

- MNIST by Yann LeCun, Corinna Cortes and Christopher Burges, from the copy that PyTorch's torchvision uses
- [Imagenette](https://github.com/fastai/imagenette) by fast.ai, a subset of ImageNet. The images belong to their
  photographers; ImageNet permits non-commercial research and educational use only.
- [Speech Commands](https://arxiv.org/abs/1804.03209) by Pete Warden, Google (CC BY 4.0)
- [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) by Zalando Research (MIT)
- [Free Spoken Digit Dataset](https://github.com/Jakobovski/free-spoken-digit-dataset) by Zohar Jackson and others
  (CC BY-SA 4.0)
- [Iris](https://archive.ics.uci.edu/dataset/53/iris) by R. A. Fisher, from the UCI repository (CC BY 4.0)
