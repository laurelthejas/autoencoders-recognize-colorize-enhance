# 🧩 Autoencoders: Feature Extraction, Colorization, Enhancement and Background Removal

Four autoencoders trained from random weights. Three learn from CIFAR-10: one describes each image with 128 numbers, used to recognize objects and find similar images, one adds color to grayscale images, and one removes noise and blur. The fourth, new in version 2, removes the background from photos, and learned from the cats and dogs of the [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/). Version 2, the current one, was trained on Kaggle's free T4 GPUs, and version 1 in Google Colab on one free T4 GPU.

| Task | Input → output | Type | Result on unseen test images |
|---|---|---|---|
| 🔎 Feature extraction | image → 128 numbers → class and similar images | Residual autoencoder with a label signal | Class recognized for 95.0% of images, and 93.3% of the 5 closest matches have the same class |
| 🎨 Grayscale to color | brightness → color | Residual U-Net (encoder-decoder with skip connections) that scores 244 colors for each pixel | Color strength 11.6, against 14.7 for the true images. PSNR 24.4 dB, against 24.8 dB for the grayscale input |
| ✨ Image enhancement | noisy, blurred copy → repaired image | Denoising autoencoder built on a residual U-Net | PSNR 23.0 → 28.6 dB, SSIM 0.724 → 0.911 |
| 🐾 Background removal | photo → the same photo with a transparent background | Residual U-Net that gives each pixel its chance of belonging to the animal | The outline overlaps the true one by 94.5% (IoU), against 34.5% for marking every pixel as the animal |

The first three results are measured on the 10,000 CIFAR-10 test images, and background removal on the 3,669 test photos of the Oxford-IIIT Pet Dataset. The table shows version 2, the recommended version, which scores higher in recognition, similar-image search, color strength and enhancement, and adds background removal. Version 1 stays in the repository with its own notebook, app and results, and [VERSIONS.md](VERSIONS.md) compares the two.

> 🌱 NOTE: CIFAR-10 images are 32×32 pixels, so the first three models see every image at that size. All damage and coloring happens to copies in memory: the dataset images themselves are never changed.

> ☁️ Kaggle provides the free T4 GPUs that train version 2, and Google Colab the GPU that trains version 1. The trained models are downloaded once and then run locally.

> 📘 [DETAILS.md](DETAILS.md) explains each model, the training and the measurements step by step.

## 🖼️ Visual results

All figures and screenshots show version 2.

**All four tasks in the app**, on AI-generated samples from `samples/`, which are not part of CIFAR-10:

<table>
<tr>
<td align="center" valign="top" width="50%"><img src="images/app_v2_features.png" width="400" alt="The version 2 app's feature extraction view: an AI-generated car recognized as automobile, its three most likely classes and its closest samples"><br>🔎 Feature extraction</td>
<td align="center" valign="top" width="50%"><img src="images/app_v2_colorization.png" width="400" alt="The version 2 app's grayscale-to-color view: the grayscale input, the colorized result and the true colors for three AI-generated samples"><br>🎨 Grayscale to color</td>
</tr>
<tr>
<td align="center" valign="top" width="50%"><img src="images/app_v2_enhancement.png" width="400" alt="The version 2 app's image enhancement view: a damaged copy, the repair and the original for three AI-generated samples"><br>✨ Image enhancement</td>
<td align="center" valign="top" width="50%"><img src="images/app_v2_background.png" width="400" alt="The version 2 app's background removal view: an AI-generated cat and dog, each with its background made transparent and its outline"><br>🐾 Background removal</td>
</tr>
</table>

The app runs on a laptop CPU, and [DETAILS.md](DETAILS.md) shows each view in full size. Results on these samples:

- 🔎 **Feature extraction:** the model names the right object for 15 of the 18 samples. For the car in the screenshot, it answers "automobile" with 89% confidence, and the two most similar samples it finds are the other two cars. Across all 18 samples, the two closest matches show the same kind of object in 31 of 36 cases.
- 🎨 **Grayscale to color:** the added colors bring all three images in the screenshot closer to their true colors, most of all the ship (PSNR from 19.4 to 28.6 dB, where higher means closer). Sky, water and grass come out best, and mostly gray or brown subjects least well.
- ✨ **Image enhancement:** every one of the 18 damaged copies comes out closer to its original. For the car, the PSNR rises from 17.3 to 20.5 dB.
- 🐾 **Background removal:** the whole animal stays, and each 256×256 photo takes about 70 milliseconds. The figure below shows all six cat and dog samples.

**Background removal** on six larger AI-generated samples of cats and dogs from `samples/`, at 256×256 pixels. The checkerboard shows where the result is transparent.

<p align="center"><img src="images/showcase_v2_background.png" width="760" alt="Background removal on six AI-generated cat and dog samples: each input photo, the photo with its background made transparent over a checkerboard, and the animal's outline"></p>

The outlines keep fur, ears and tails, and remove backgrounds as different as a kitchen, grass, a window, a beach and a sofa.

> 🤖 AI-GENERATED INPUTS: The sample images in the screenshots and the "input photo" row of the background figure were created with Stable Diffusion 1.5. They are not photographs. Every other image there is made from them by the code here or is the output of the models here.

## 📊 Results

Measured on the 10,000 CIFAR-10 test images, none of which are used in training:

| Measurement | Version 2 | Version 1 |
|---|---|---|
| 🔎 Class recognized from the 128 numbers (chance: 10%) | 95.0% | 89.4% |
| 🔎 The same, averaged over 10 flipped and shifted views, as in the app | 95.6% | 91.0% |
| 🔎 Linear classifier on raw pixels / untrained encoder / trained encoder | 28.2% / 40.1% / 94.8% | 28.1% / 36.5% / 88.8% |
| 🔎 Share of the 5 closest matches with the same class (chance: about 10%) | 93.3% | 85.9% |
| 🎨 PSNR: grayscale input / colorized | 24.8 / 24.4 dB | 24.8 / 24.6 dB |
| 🎨 Color strength: true images / colorized | 14.7 / 11.6 | 14.7 / 10.4 |
| ✨ PSNR: damaged copy / repaired | 23.0 / 28.6 dB | 23.0 / 28.1 dB |
| ✨ SSIM: damaged copy / repaired | 0.724 / 0.911 | 0.724 / 0.901 |

PSNR and SSIM measure closeness to the original image: higher is closer. [DETAILS.md](DETAILS.md) explains each measurement.

**Background removal**, new in version 2, measured once on the 3,669 test photos of the Oxford-IIIT Pet Dataset, none of which are used in training, at 128×128 pixels. The thin border band around each animal, where the exact edge is uncertain, is left out:

| Measurement | Version 2 |
|---|---|
| 🐾 Outline overlap (IoU), average over the photos | 94.5% |
| 🐾 Outline overlap (IoU), over all pixels | 94.6% |
| 🐾 Pixels marked correctly as animal or background | 98.1% |
| 🐾 For comparison: every pixel marked as the animal | 34.5% |

IoU (intersection over union) divides the pixels that both the model and the true outline mark as the animal by the pixels that either of them marks. 100% is a perfect match.

## 🔁 Encoder and decoder

All four models have two halves:

- The **encoder** shrinks the image step by step (for CIFAR-10, 32×32 → 16×16 → 8×8 → 4×4 pixels), keeping more channels at each step, so it trades detail about where things are for a description of what is there.
- The **decoder** reverses this, growing the description back into a full-size image.

In the feature-extraction model, the only link between the two halves is 128 numbers, about 4% of the 3,072 numbers in an image. These 128 numbers are the features, together called a feature vector or embedding: they are used to recognize the object and to find similar images. They are continuous values describing the whole image, not tokens, which are discrete units from a fixed vocabulary, as in language models. The decoder serves training only. It never sees the original image and does not know what it looks like: its only input is the 128 numbers, from which it tries to redraw the image. Having to make that drawing possible forces the 128 numbers to hold the essentials of the image. The original image is not changed in any way.

The U-Net used for colorization, enhancement and background removal adds skip connections, which pass the detail from each encoder step directly to the matching decoder step. The decoder can then keep sharp edges, which these tasks need. For background removal, it works on 128×128 photos and halves them four times (128 → 8), and its decoder gives every pixel a chance of belonging to the animal.

Version 2 builds both halves from residual blocks, which add each block's result to its own input, so the networks can be deeper and still train well. [DETAILS.md](DETAILS.md) has a diagram of each model in both versions.

![Feature extraction: the encoder shrinks the image to 128 numbers, and a classifier gives the class and the 5 most similar images. Colorization and enhancement: the encoder shrinks the grayscale or damaged image, and the decoder grows it back into a color or repaired image, with skip connections passing the fine detail across. Background removal: the encoder shrinks a 128×128 photo of a cat or a dog to 8×8, and the decoder grows it back into a cut-out with the background made transparent.](images/autoencoder_flow.svg)

## 🪜 Which version to choose

| Version | Folder | Best for |
|---|---|---|
| ⭐ Version 2 | `v2/` | All four tasks, including background removal, with deeper models that recognize objects more reliably, give stronger colors and repair images more sharply than version 1. The recommended version |
| Version 1 | the root folder | A quick first look at how autoencoders work: three small models, trained in about 14 minutes on one free GPU |

The files in the root folder are version 1, kept as the simplest starting point.

## ☁️ Train the models

**Version 2, on Kaggle:**

1. 📓 On [Kaggle](https://www.kaggle.com), create a notebook, choose *File → Import Notebook* and pick `v2/autoencoder_v2.ipynb`.
2. ⚙️ In the notebook's settings, set *Accelerator* to *GPU T4 x2* and turn *Internet* on, for the CIFAR-10 download.
3. ▶️ Choose *Save Version → Save & Run All*, which keeps the run going with the browser closed. Select `QUICK_CHECK` in the Settings cell first for a test of every cell in a few minutes, with poor results.
4. 💾 When the run ends, `autoencoders_v2.pt` is in the notebook's output.

⏱️ The full run took 131 minutes on two T4 GPUs (150 epochs for the feature model, 100 for the color model, 100 for enhancement).

**Background removal (version 2), on Kaggle:** import `v2/background_removal_v2.ipynb` the same way, with *GPU T4 x2* (one GPU is enough) and *Internet* on, for the Oxford-IIIT Pet download, then *Save Version → Save & Run All*. Training took 26 minutes on one T4 GPU (100 epochs), and `background_remover_v2.pt` is then in the notebook's output.

**Version 1, on Google Colab:** upload `autoencoder.ipynb` with *File → Upload notebook*, choose *Runtime → Change runtime type → T4 GPU*, then *Runtime → Run all*. The full run took about 14 minutes (40, 30 and 15 epochs). Google Drive, if connected, keeps a copy of the trained models.

## 🖥️ Use the app

The app runs the trained models locally, on a CPU or a GPU. Choose one of the four capabilities, then pick AI-generated sample images from `samples/` or upload others, one or several at a time. For the first three, every image is cropped to a square and resized to 32×32 pixels. Background removal keeps each photo's shape, up to 512 pixels on the longest side. Each image gets its own result panel.

| Capability | What it shows for each image |
|---|---|
| 🔎 Feature extraction | The three most likely classes, the 128 extracted numbers, and the five samples of the recognized class with the closest features |
| 🎨 Grayscale to color | The grayscale input, the colorized result and, for a color image, the true colors |
| ✨ Image enhancement | A damaged copy (blur and noise set with sliders), the repaired image and the original, or the repair of an image that is already damaged |
| 🐾 Background removal | The photo, the photo with its background made transparent over a checkerboard, the animal's outline, and a button to download a PNG with a transparent background |

The screenshots under 🖼️ Visual results show each view.

Requirements: Python 3.11 or newer.

1. 📥 Get the code and install the libraries:
   ```
   git clone https://github.com/laurelthejas/autoencoders-recognize-colorize-enhance-segment.git
   cd autoencoders-recognize-colorize-enhance-segment
   python -m venv .venv
   .venv\Scripts\activate          (macOS or Linux: source .venv/bin/activate)
   pip install -r requirements.txt
   ```
2. 💾 Download `autoencoders_v2.pt` from the Kaggle notebook's output and save it in the repository as `weights/v2/autoencoders_v2.pt`. For background removal, save `background_remover_v2.pt` from its notebook's output as `weights/v2/background_remover_v2.pt`. The app offers each capability whose weights are present. The `weights/` folder is ignored by git.
3. ▶️ Run `streamlit run v2/app.py` and open http://127.0.0.1:8503.

For version 1, save `autoencoders.pt` from `MyDrive/autoencoder/` in Google Drive as `weights/autoencoders.pt` and run `streamlit run app.py`.

⏱️ On a 6-thread laptop CPU, all three version 2 tasks together took about 196 milliseconds per image, including recognition averaged over 10 views. Version 1 took about 33. Background removal took about 70 milliseconds for a 256×256 photo.

## 🧪 Test samples

| Path | What it is |
|---|---|
| `samples/` | 22 AI-generated 32×32 images: 3 each of airplanes, automobiles, ships, trucks, cats and dogs, and 4 images outside the 10 classes (tulips, a bowl of fruit, a mountain lake and a hot air balloon) |
| `samples/pet_*.png` | 6 AI-generated 256×256 photos, 3 of cats and 3 of dogs, for background removal |

> 🤖 AI-GENERATED: The images in `samples/` were created with Stable Diffusion 1.5 at 512×512 pixels and reduced to 32×32, or to 256×256 for the cat and dog photos. They are not photographs and do not show real animals, vehicles or places.

🔎 With the version 2 models, the app recognized 15 of the 18 AI-generated samples, both with a single view and averaged over 10 flipped and shifted views. It misread the cat lying on a rug as an automobile, and the black cat and the border collie as horses. Version 1 recognized 16 of 18 with 10 views and 14 with one. The enhancement improved all 18 damaged copies in both versions. These images differ in style from the CIFAR-10 photos the models learned from, which partly explains the lower recognition rate than on the test images.

🌍 The 4 AI-generated images outside the 10 classes show how far the models carry over: enhancement repairs all four, while colorization and recognition stay tied to what CIFAR-10 contains. [DETAILS.md](DETAILS.md#-beyond-cifar-10) shows the repairs and explains why.

🐾 On the 6 cat and dog samples, background removal keeps the whole animal, including fur, ears and tails. The thinnest parts, such as the beagle's legs, come out partly transparent.

## 📝 Notes

- 🏷️ The feature-extraction model learns from the class labels as well as from the decoder's redrawing. An earlier version, trained on redrawing alone (with a shallower encoder and no random flips or shifts), grouped images by color and layout more than content: a linear classifier on its features scored 37.7%, against 37.3% for an untrained encoder.
- 🎨 Colorization has no single right answer, since a car could be red or blue. A model trained on average error tends toward safe, muted colors, which the notebook measures as color strength. Version 2 scores 244 colors for each pixel and counts rare colors more, which gives stronger colors than version 1. PSNR counts a plausible but wrong color, such as a white car colored yellow, as an error, so the colorized images score slightly below the grayscale input while adding plausible colors.
- 🐾 Background removal learned from photos of cats and dogs, so it is at its best when a cat or a dog is the main subject of the photo.
- 🔍 The CIFAR-10 results are measured on its 10,000 test images, and background removal on the 3,669 test photos of the Oxford-IIIT Pet Dataset. None of them are used in training.

## 📁 Files

| File | What it is |
|---|---|
| 📓&nbsp;`v2/autoencoder_v2.ipynb` | The version 2 Kaggle notebook: data, the three CIFAR-10 models, training on two GPUs and measurements |
| 📓&nbsp;`v2/background_removal_v2.ipynb` | The version 2 Kaggle notebook for background removal: the Oxford-IIIT Pet data, the model, training and measurements |
| 🖥️&nbsp;`v2/app.py` | A Streamlit app to try the four version 2 models locally |
| 🧩&nbsp;`v2/autoencoder_models.py` | The version 2 models, used by the version 2 app |
| 📓&nbsp;`autoencoder.ipynb` | The version 1 Colab notebook, with the outputs of a T4 run |
| 🖥️&nbsp;`app.py` | The version 1 app |
| 🧩&nbsp;`autoencoder_models.py` | The version 1 models and the image helpers both apps use |
| 📘&nbsp;`DETAILS.md` | How the models, the training, the measurements and the apps work, with a diagram of each model |
| 🆚&nbsp;`VERSIONS.md` | Version 1 and version 2 side by side |
| 📚&nbsp;`REFERENCES.md` | Acknowledgments for the datasets, the image generator and the libraries, and the papers behind the methods |
| 📦&nbsp;`requirements.txt` | The libraries the apps need |
| 🔒&nbsp;`.streamlit/config.toml` | Keeps the app reachable only from the computer it runs on |
| 🧪&nbsp;`samples/` | AI-generated sample images for the app: 32×32 images, and 256×256 photos of cats and dogs |
| 🖼️&nbsp;`images/` | The figures for both versions: recognition results, background removal on the AI-generated samples, enhancement beyond CIFAR-10, diagrams of how the models work, loss curves, and screenshots of the apps |

The datasets are downloaded at run time, and no dataset photos are stored in this repository. Trained weights stay in the notebook's output (on Kaggle for version 2, in Google Drive for version 1), not in this repository.

## ⚖️ License

MIT: see [LICENSE](LICENSE).

Datasets, models and libraries by other authors, including the Oxford-IIIT Pet Dataset (CC BY-SA 4.0), are acknowledged in [REFERENCES.md](REFERENCES.md).

## 🔗 Related projects

- [🎨 Diffusion Models: Image Generation and Captioning](https://github.com/laurelthejas/diffusion-models-image-generation-and-captioning): fine-tunes Stable Diffusion for text-to-image and image-to-image, and trains a text-to-image diffusion model from scratch on Fashion-MNIST.
- [📖🖋️ C-Caption Transformer](https://github.com/laurelthejas/c-caption-transformer): a decoder-only transformer built and trained from scratch that writes short C programs from English captions with a plan and an explanation, explains code, answers questions about C and fixes code that does not build.
- [🧭 Travel Guide Assistant: RAG vs GraphRAG vs Agentic RAG](https://github.com/laurelthejas/travel-guide-assistant): answers questions about 10 city travel guides with RAG, GraphRAG and Agentic RAG side by side, and offers them through an MCP server and a browser agent, all running locally on a laptop CPU.
- [🎙️ State Space Models for Speech Recognition](https://github.com/laurelthejas/state-space-models-speech-recognition): S4D and Mamba-2-style state space models built and trained from scratch: a keyword spotter for spoken commands, and an open-vocabulary speech recognizer that writes English in pieces of words, with a word list and a language model that keep real words and likely sentences.
