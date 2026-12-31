# 🧩 Versions

Both versions train the same three tasks from random weights on CIFAR-10 and are measured on the same 10,000 test images, which are never used in training. The enhancement test images get the same damage in both versions, so their numbers compare directly. 💻 Version 1 was trained on one free T4 GPU in Google Colab, and version 2 on two free T4 GPUs in Kaggle. Version 2 is recommended: it scores higher in recognition, similar-image search, color strength and enhancement. It also adds a fourth task, background removal, [described below](#-new-in-version-2-background-removal).

## 📊 Results side by side

| | Measurement | Version 1 | Version 2 |
|---|---|---|---|
| 🔎 | Class recognized from the 128 numbers | 89.4% | 95.0% |
| 🔎 | The same, averaged over 10 flipped and shifted views, as in the app | 91.0% | 95.6% |
| 🔎 | Linear classifier on raw pixels / untrained encoder / trained encoder | 28.1% / 36.5% / 88.8% | 28.2% / 40.1% / 94.8% |
| 🔎 | Share of the 5 closest matches with the same class | 85.9% | 93.3% |
| 🎨 | Color strength (true images: 14.7) | 10.4 | 11.6 |
| 🎨 | PSNR of the colorized images (grayscale input: 24.8 dB) | 24.6 dB | 24.4 dB |
| 🎨 | Pixels within 10 Lab units of the true color (grayscale input: 47.2%) | not measured | 47.3% |
| ✨ | PSNR: damaged copy → repaired | 23.0 → 28.1 dB | 23.0 → 28.6 dB |
| ✨ | SSIM: damaged copy → repaired | 0.724 → 0.901 | 0.724 → 0.911 |

Chance for recognition is 10%. PSNR and SSIM measure closeness to the original image: higher is closer.

## 🔧 What changed

| | Version 1 | Version 2 |
|---|---|---|
| 🔎 Feature model | Convolutional autoencoder, 2.9 million parameters | Residual encoder, 12.6 million parameters |
| 🎨 Color model | U-Net that predicts one color per pixel, 4.3 million parameters | Residual U-Net that scores 244 color bins per pixel and also predicts the class, 14.4 million parameters |
| ✨ Enhancement model | U-Net, 4.3 million parameters | Residual U-Net that predicts a correction for the damaged image, 14.4 million parameters |
| ✨ Enhancement loss | Average squared error | Average absolute error, plus SSIM and an edge term that reward sharp edges |
| 🔁 Passes over the 50,000 training images | 40 / 30 / 15 (features / color / enhancement) | 150 / 100 / 100 |
| 💻 Trained on | Google Colab, one free T4 GPU, about 14 minutes | Kaggle, two free T4 GPUs, 131 minutes |

- 🔎 **Recognition and search** gained the most. The deeper residual encoder and the longer training raised recognition by 5.6 points and the share of matching neighbors by 7.4 points.
- ✨ **Enhancement** repairs a little more: 0.5 dB more PSNR and 0.010 more SSIM, with sharper edges.
- 🎨 **Colorization** is a trade-off. Scoring color bins, with rare colors counting more, gives stronger colors (11.6 against 10.4). PSNR counts a plausible but wrong color as an error, so the bolder guesses cost 0.2 dB. Version 2 does best on large areas with typical colors, such as sky, water and grass, and least well on mostly gray or brown subjects.

## 🧭 Each model in both versions

The diagrams show how each model turns its input into its result, first in version 1 and then in version 2. [DETAILS.md](DETAILS.md) explains each step.

### 🔎 Recognize

Version 1: convolutional layers.

![Version 1 recognition: a 32×32 image goes through the encoder, made of convolutional layers that halve its size three times, to 128 numbers. One linear layer turns them into one of 10 classes, and the same numbers find the 5 most similar images. A decoder, used only in training, redraws the image from the 128 numbers.](images/v1_recognize.svg)

Version 2: the same path, with residual blocks and a deeper encoder.

![Version 2 recognition: a 32×32 image goes through the encoder, made of residual blocks that halve its size three times, to 128 numbers. A classifier turns them into one of 10 classes, and the same numbers find the 5 most similar images. A decoder, used only in training, redraws the image from the 128 numbers.](images/v2_recognize.svg)

### 🎨 Colorize

Version 1: one color for each pixel.

![Version 1 colorization: the brightness of a grayscale image goes through the encoder and decoder, joined by skip connections, to one color, a and b, for each pixel. The original brightness and the predicted a and b make the color image. In training, the error compares a and b with the true colors.](images/v1_colorize.svg)

Version 2: a score for each of 244 colors at every pixel, and a class guess in training.

![Version 2 colorization: a grayscale image goes through the encoder and decoder, joined by skip connections, to a score for each of 244 colors at every pixel, which gives the color image. A class guess from the middle is used only in training.](images/v2_colorize.svg)

### ✨ Enhance

Version 1: a correction learned with the average squared error.

![Version 1 enhancement: the image is copied and damaged with blur and noise. The U-Net looks at the damaged copy and predicts a correction for each pixel. The damaged copy is added back to the correction, which gives the repaired image. In training, the average squared error compares it with the original.](images/v1_enhance.svg)

Version 2: residual blocks, and an error that also rewards sharp edges.

![Version 2 enhancement: the image is copied and damaged with blur and noise. The U-Net looks at the damaged copy and predicts a correction for each pixel. The damaged copy is added back to the correction, which gives the repaired image. In training, the repaired image is compared with the original.](images/v2_enhance.svg)

## 🐾 New in version 2: background removal

A fourth model, with no version 1 counterpart, finds the pixels that belong to a cat or a dog and makes the rest transparent. It learned from the [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/), photos with hand-drawn outlines.

![Background removal: a photo resized to 128×128 pixels goes through the encoder, which halves its size four times, and the decoder, which grows it back, joined by skip connections. The result is a chance from 0 to 1 for each pixel that it belongs to the animal, which becomes the transparency of the photo at its own size. In training, the error has a per-pixel part and an overlap part, with the border left out.](images/v2_background.svg)

| Measurement on the 3,669 test photos | Version 2 |
|---|---|
| Outline overlap (IoU), average over the photos | 94.5% |
| Pixels marked correctly as animal or background | 98.1% |
| For comparison: every pixel marked as the animal | 34.5% |

The model is a residual U-Net with 14.4 million parameters that sees each photo at 128×128 pixels. Training took 26 minutes on one free T4 GPU in Kaggle.

## 📁 Where to find each version

| | Version 1 | Version 2 |
|---|---|---|
| 📓 Notebook | `autoencoder.ipynb` (Colab) | `v2/autoencoder_v2.ipynb` (Kaggle) |
| 🖥️ App | `app.py` | `v2/app.py` |
| 🧩 Model code | `autoencoder_models.py` | `v2/autoencoder_models.py` |
| 💾 Weights | `weights/autoencoders.pt` | `weights/v2/autoencoders_v2.pt` |
| 🐾 Background removal | none | `v2/background_removal_v2.ipynb` and `weights/v2/background_remover_v2.pt` |
