# 🧩 How the Autoencoders Work

This page explains the models: how the encoder and decoder work, how each model is trained, and what each measurement means. It starts with the basics: neural networks, a tiny autoencoder in PyTorch, backpropagation, the optimizers and the guards against overfitting. Sections 1 to 4 and 6 cover version 1 in `autoencoder.ipynb`, section 5 covers the training of both versions, and section 7 covers what version 2, the recommended version, changes, in `v2/autoencoder_v2.ipynb`, and its fourth model, background removal, in `v2/background_removal_v2.ipynb`. For setup steps, see the [README](README.md).

The whole path, with the section that explains each part:

![Training on CIFAR-10: copies of the 50,000 training images, made grayscale or damaged in memory, train the three models that recognize, colorize and enhance with a shared loop, and 10,000 test images kept out of training measure them. Training on cats and dogs: 3,680 photos of the Oxford-IIIT Pet Dataset with their outlines, varied on the GPU, train a U-Net that removes the background, and 3,669 test photos kept out of training measure it. The app: an image, a sample or an upload, is resized to 32×32 pixels, or 128×128 for background removal, and the chosen model gives the result.](images/autoencoder_inside.svg)

## 🧠 The basics

A short tour of the ideas the rest of the page builds on.

### 🧮 A neural network

A neural network is a long chain of simple calculations, each controlled by numbers called weights. A layer multiplies its inputs by its weights, adds them up and passes the result on. Between layers, a simple rule called ReLU keeps positive values and turns negative ones into 0, which lets the chain describe curved, complicated patterns and not only straight lines. At the start the weights are random, so the output means nothing. Training adjusts them a little at a time until the output is useful. The version 2 feature model has 12.6 million weights.

### 🛠️ An autoencoder in PyTorch

PyTorch is the Python library used here to build and train the networks. A tiny autoencoder, far smaller than the ones here, shows the shape:

```python
import torch.nn as nn

encoder = nn.Sequential(                                        # 3×32×32 image → 128 numbers
    nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.ReLU(),        # → 32×16×16
    nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),       # → 64×8×8
    nn.Flatten(), nn.Linear(64 * 8 * 8, 128))
decoder = nn.Sequential(                                        # 128 numbers → 3×32×32 image
    nn.Linear(128, 64 * 8 * 8), nn.Unflatten(1, (64, 8, 8)),
    nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.ReLU(),    # → 32×16×16
    nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1), nn.Sigmoid())  # → 3×32×32, values 0 to 1

features = encoder(images)      # the 128 numbers
redrawn = decoder(features)     # the attempt to redraw the image
```

`Conv2d` slides small filters over the image, and with `stride=2` it halves the size. `Linear` connects every input to every output. `ConvTranspose2d` doubles the size again. The real models add more layers, batch normalization and residual blocks, but keep the same two halves.

### ↩️ Backpropagation: learning from the error

Each training step has four parts:

1. **Forward pass:** the network processes a batch of images.
2. **Loss:** one number measures how wrong the outputs are, such as the average squared difference between the redrawn and the original pixels.
3. **Backpropagation:** PyTorch works backward through the chain of calculations and finds, for every weight, how the loss changes when that weight changes (its gradient). The gradient shows which way to move the weight, and how much it matters.
4. **Update:** the optimizer moves every weight a small step in the direction that lowers the loss.

```python
loss = F.mse_loss(decoder(encoder(images)), images)   # how wrong the redrawing is
optimizer.zero_grad()                                 # clear the previous step's gradients
loss.backward()                                       # backpropagation: a gradient for every weight
optimizer.step()                                      # move every weight to lower the loss
```

One pass over all 50,000 training images is one epoch. In version 2 this adds up to about 29,000 steps for the feature model and 39,000 for each CIFAR-10 U-Net. The background removal model learns from 3,312 photos (the 3,680 training photos less the 368 kept aside), in about 10,400 steps.

### 🧭 The optimizer: SGD, Adam and AdamW

The optimizer decides how big each weight's step is.

- **SGD with momentum** (the version 2 feature model) steps against the gradient and keeps part of its previous step, like a ball rolling downhill that does not stop at every small bump.
- **Adam** (all version 1 models) gives every weight its own step size, based on how large and how steady its recent gradients have been, so weights with small or noisy gradients still learn at a sensible pace.
- **AdamW** (the version 2 U-Nets) is Adam with weight decay kept separate: every step also shrinks each weight slightly toward zero, so weights stay small unless the data really needs them large.

```python
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
```

The learning rate, the size of the steps, follows the one-cycle schedule in section 5.

### 🛡️ Less overfitting

Overfitting means a model memorizes its training images instead of learning what holds for new ones: the training loss keeps falling, while results on new images stop improving or get worse. These techniques work against it here:

| | Technique | What it does | Used in |
|---|---|---|---|
| 🔒 | Separate test images | The 10,000 test images are never used in training, so every result shows how the models do on images they have not seen | Both versions |
| 🔀 | Random flips and shifts | Each training image is mirrored at random and shifted by up to 4 pixels, so the model sees a slightly different picture every epoch and cannot memorize exact pixels | The feature model in both versions. The version 2 color and enhancement models also flip at random |
| 🌧️ | Fresh damage | Each training image gets new random blur and noise every time it is used, so the enhancement model never sees the same damaged copy twice | Both versions |
| ⚖️ | Weight decay | Shrinks every weight a little at each step, which favors simpler solutions | Version 2 (0.0005 for SGD, 0.0001 for AdamW) |
| 🎯 | Label smoothing | The classifier aims at about 90% for the right class rather than 100%, so it does not grow overconfident on its training images | The version 2 feature model |
| 🤝 | Two goals at once | The feature model must both redraw the image and name its class, and the version 2 colorizer also guesses the class, so neither can lean on a shortcut that serves only one goal | Both versions |
| 📏 | Batch normalization | Rescales the values inside the network for each batch. It mainly steadies training, and the small differences between batches add a mild extra guard | Both versions |

## 🔁 1. Encoder and decoder

### The idea

An autoencoder has two halves. The encoder turns an image into a short list of numbers, and the decoder turns that list back into an image. Training compares the decoder's image with a target image and adjusts both halves to bring them closer. Turning an image into fewer numbers and back is also a form of image compression: the feature model keeps 128 numbers for an image of 3,072, 24 times fewer, and uses them here to recognize objects and find similar images.

The dataset images are never changed. Every image the models produce, whether colorized or repaired, is a new image computed from a copy in memory, and the figures always show it next to the untouched original.

### The encoder

The encoder works in steps. Each step halves the width and height of the image and increases the number of channels, the separate values stored for each position:

| Step | Size | Channels | Numbers in total |
|---|---|---|---|
| Input image | 32×32 | 3 (red, green, blue) | 3,072 |
| After step 1 | 16×16 | 64 | 16,384 |
| After step 2 | 8×8 | 128 | 8,192 |
| After step 3 | 4×4 | 256 | 4,096 |
| Bottleneck | none | none | 128 |

Each step is made of convolutional layers: small 3×3 filters that slide over the image and respond to patterns such as edges, color changes and textures. The early steps respond to simple patterns at specific positions, and the later steps combine them into larger shapes over the whole image. The last layer turns the 4,096 numbers into 128, the bottleneck.

### The decoder

The decoder mirrors the encoder: it turns the 128 numbers back into 4×4×256 values, then doubles the size at each step (4 → 8 → 16 → 32) while reducing the channels, ending with 3 color channels between 0 and 1.

The decoder never sees the original image and does not know what it looks like. Its only input is the 128 numbers, from which it tries to redraw the image, so whatever those numbers do not hold is missing from the drawing. The original image stays unchanged.

### Why the drawings are not shown

In the feature-extraction model, the decoder serves training only. 128 numbers are about 4% of the 3,072 in an image, so the encoder has to choose what to keep, and training rewards it for keeping what lets the decoder redraw the image. Training compares the drawing with the original pixel by pixel, using mean squared error. When the decoder is unsure where an edge goes, a soft average costs less than a sharp edge in the wrong place, so its drawings keep the main colors and layout but not the edges and fine detail. They show what the 128 numbers hold about appearance. What they hold about content is measured by recognition and search instead, so the drawings are not part of the results.

### Autoencoder or U-Net

| | Plain autoencoder | U-Net |
|---|---|---|
| The path through the middle | Everything passes through a narrow bottleneck, here 128 numbers | Skip connections also carry detail straight across at each size |
| What it keeps | A short summary of the whole image, not its exact pixels | Exact edges and fine detail, plus the view of the whole image from the middle |
| Used here for | 🔎 Feature extraction, where the 128 numbers are the result | 🎨 Colorization, ✨ enhancement and 🐾 background removal, where the output is a new image that must line up with the input pixel for pixel |

In short: when the goal is a compact description, the narrow bottleneck is the point. When the goal is a new version of the same image, the skip connections keep its detail. Section 3 explains the U-Net in full.

## 🔎 2. Feature extraction

![Version 1 recognition: a 32×32 image goes through the encoder, made of convolutional layers that halve its size three times, to 128 numbers. One linear layer turns them into one of 10 classes, and the same numbers find the 5 most similar images. A decoder, used only in training, redraws the image from the 128 numbers.](images/v1_recognize.svg)

### The model

A convolutional autoencoder with the steps above (2.9 million parameters). Each encoder step has two convolutional layers: one that halves the size and one that refines the result at the new size.

### Why it also learns the labels

Redrawing the image is the only goal of a plain autoencoder, and it mostly teaches color and layout: a brown bird on grass and a frog on grass end up with similar numbers. In a full run of an earlier version, trained on redrawing alone with one convolutional layer per step and no random flips or shifts, a linear classifier on the encoder's 128 numbers scored 37.7% on the test images, barely above the 37.3% of an encoder with random weights.

The model therefore has a small classifier that predicts the class (airplane, automobile, cat and so on) from the same 128 numbers, and training adds its error to the redrawing error. In simplified form:

```python
z = autoencoder.encode(images)                                 # the 128 numbers for each image
rebuild = F.mse_loss(autoencoder.decoder(z), images)           # how far the redrawing is from the original
classify = F.cross_entropy(autoencoder.classifier(z), labels)  # how wrong the predicted class is
loss = rebuild + 0.1 * classify                                # both errors train the same 128 numbers
```

Both errors flow back into the same encoder, so its 128 numbers must hold enough about appearance to redraw the image and enough about content to name it.

The weight of 0.1 was chosen by comparing 0, 0.01, 0.1 and 1 in a short test: higher weights grouped images by class better and redrew them less sharply, and 0.1 gave most of the grouping for a moderate loss of sharpness.

Each training image is also flipped left to right at random and shifted by up to 4 pixels, so the model learns what the image shows rather than exact pixel positions.

### The measurements

| Measurement | What it shows | Result |
|---|---|---|
| Recognition | How often the class predicted from the 128 numbers is right, overall and for each class | 89.4% |
| Linear classifier | A new linear classifier fitted on 10,000 training images: raw pixels / untrained encoder / trained encoder | 28.1% / 36.5% / 88.8% |
| Same-class matches | For each test image, how many of the 5 test images with the closest features share its class (chance is about 10%) | 85.9% |
| Decoder drawings | How close the decoder's drawings are to the originals (PSNR, see the glossary), used only for training | 21.0 dB |

The notebook also draws a map of 2,000 test images with t-SNE, which places images with similar features near each other in two dimensions, and a grid with the first automobile, ship, cat and dog in the test set, each followed by its five closest matches and labeled with its class. Each grid row searches the test images labeled with the class the model recognizes in the query, among six classes (airplane, automobile, ship, truck, cat and dog), and its label shows both the query's true class and the recognized one. A misrecognized query therefore shows matches of the wrong class, visibly. The same-class share above uses no such filter: it ranks all 10,000 test images by their features alone.

Recognition is lowest for cats (78%) and dogs (82%), which CIFAR-10 shows in similar poses and settings, and highest for automobiles (96%) and ships (95%).

After training, the notebook also prints the feature vector of each of the eight CIFAR-10 test images shown in the figures (the first 8 of its 128 numbers) with the class recognized from them. The numbers are learned, so no single number has a fixed meaning such as "furry" or "metallic". The classifier and the search use all 128 together. "Closest" means the highest cosine similarity: the angle between two lists of 128 numbers, ignoring their size. The search, in simplified form:

```python
features = F.normalize(autoencoder.encode(images), dim=1)  # 128 numbers per image, scaled to length 1
similarity = features[queries] @ features.T                # cosine similarity of each query with every image
similarity[range(len(queries)), queries] = -1              # leave out the query image itself
closest = similarity.topk(5, dim=1).indices                # the 5 most similar images for each query
```

Once every list has length 1, multiplying two lists number by number and adding up the results gives their cosine similarity, so one matrix product compares each query with all 10,000 test images at once.

## 🎨 3. Grayscale to color

![Version 1 colorization: the brightness of a grayscale image goes through the encoder and decoder, joined by skip connections, to one color, a and b, for each pixel. The original brightness and the predicted a and b make the color image. In training, the error compares a and b with the true colors.](images/v1_colorize.svg)

### The Lab color space

RGB mixes brightness and color in all three channels. The Lab color space separates them: L is brightness, and a (green to red) and b (blue to yellow) are color. A grayscale image is exactly the L channel, so the model receives L and predicts a and b. The output combines the model's a and b with the original L, so the brightness and fine detail of the output always match the original.

### The U-Net

A U-Net is an encoder-decoder with skip connections: at each size, the decoder receives the encoder's values from the same size as well as its own. Detail such as edges travels across directly, while the narrow middle (4×4) gives each position a view of the whole image, which helps decide, for example, that a large blue area at the top is likely sky.

The same U-Net design is used for enhancement. It has 4.3 million parameters, with 48, 96, 192 and 384 channels at the four sizes. Strictly, it is not a classic autoencoder, because its output differs from its input and the skip connections let detail bypass the middle, but it keeps the encoder-decoder shape.

### Training

- The output passes through tanh to keep a and b between -1 and 1, and the error is the smooth L1 loss, which is less sensitive to large differences than squared error.
- The last layer starts at zero, so before training the model predicts no color and outputs the grayscale image itself. Training then adds color where it learns to.
- The color model trains for 30 epochs, the feature model for 40 and the enhancement model for 15.

In simplified form:

```python
nn.init.zeros_(colorizer.out.weight)          # before training: predict no color at all
nn.init.zeros_(colorizer.out.bias)

lab = to_lab(images)                          # brightness L, then the color channels a and b
L, ab = lab[:, :1], lab[:, 1:]
predicted_ab = torch.tanh(colorizer(L))       # the model sees only L, and tanh keeps a and b between -1 and 1
loss = F.smooth_l1_loss(predicted_ab, ab)     # compared with the true colors

colorized = to_rgb(L, predicted_ab)           # the original brightness with the predicted colors
```

The model never sees the true colors as input, only as the answer it is compared with. The last line is also how the app builds its result: the brightness comes from the input image, and only the color comes from the model.

### Why the colors are muted

Colorization has no single right answer: a car could be red or blue. When several colors are equally likely, an average error is smallest for a color in between, which is often grayish. The notebook measures this as color strength, the average distance of a and b from gray, compared with the true images.

| Measurement | Result |
|---|---|
| PSNR: grayscale input against true colors | 24.8 dB |
| PSNR: colorized against true colors | 24.6 dB |
| Color strength: true images | 14.7 |
| Color strength: colorized | 10.4 |

PSNR counts a plausible but wrong color as an error: a white car colored yellow scores worse than the same car left gray. This is why the colorized images score slightly below the grayscale input while adding plausible colors, such as blue water and sky, and green and brown grass. Color strength measures how vivid the colors are, whether or not they match.

An earlier run with 15 epochs scored 25.1 dB with a color strength of 10.0. With 30 epochs the colors are stronger, the PSNR is 0.5 dB lower, and the training loss is about half (0.0017 against 0.0035), a sign that the model starts to fit its training images more closely than new ones. The notebook keeps 30 epochs for the more vivid colors.

## ✨ 4. Image enhancement

![Version 1 enhancement: the image is copied and damaged with blur and noise. The U-Net looks at the damaged copy and predicts a correction for each pixel. The damaged copy is added back to the correction, which gives the repaired image. In training, the average squared error compares it with the original.](images/v1_enhance.svg)

### The damage

During training, each image is copied and damaged with a random amount of blur (a Gaussian blur of 0.5 to 1.5 pixels) and random noise (a standard deviation of up to 0.1, with pixel values from 0 to 1). The original image is the target the model learns to recover. The test images get the same kinds of damage, generated from a fixed seed so every run is measured on identical damaged copies.

### The model

The same U-Net design as the color model, used as a denoising autoencoder: it learns to recover a clean image from a damaged one. It predicts a correction that is added to the damaged copy, which is easier to learn than drawing the whole image, since most of each image is already right. The last layer starts at zero, so before training the model returns the damaged copy unchanged.

In simplified form:

```python
damaged = degrade(images)                  # new random blur and noise each time
repaired = damaged + enhancer(damaged)     # the model predicts only a correction
loss = F.mse_loss(repaired, images)        # compared with the untouched original
```

The model learns what blur and noise look like and how to undo them, because the damage is random and only the original stays the same. The app runs the same middle line, either on the uploaded image or on a copy of it that it damages first.

| Measurement | Damaged copy | Repaired |
|---|---|---|
| PSNR | 23.0 dB | 28.1 dB |
| SSIM | 0.724 | 0.901 |

PSNR is averaged over all 10,000 test images, and SSIM over the first 1,000.

## 🚀 5. Training

Version 1 trains in Google Colab on one free T4 GPU, and version 2 on Kaggle on two free T4 GPUs.

### The shared training loop

In both versions, all three models use the same loop:

- A **one-cycle learning rate** that rises for the first part of training and then falls, which speeds up early training and settles the model at the end.
- **Mixed precision** on the GPU: most calculations run in 16-bit numbers, which a T4 handles faster.
- The training and test images are kept on the GPU as 8-bit pixels (about 180 MB), so no time is spent loading images during training.

The optimizer differs. Version 1 uses **Adam** for all three models. Version 2 uses **SGD with momentum** for the feature model, which behaves much like an image classifier, and **AdamW** for the U-Nets, including the background removal model, with the gradients of the enhancement model capped so that one bad batch cannot throw training off.

### The settings

| Setting | Version 1 | Version 2 | What it does |
|---|---|---|---|
| `QUICK_CHECK` | off | off | 1 epoch on 2,000 images, to check every cell in a few minutes |
| `FEATURE_EPOCHS` | 40 | 150 | Passes over the 50,000 training images for the feature-extraction model |
| `COLOR_EPOCHS` | 30 | 100 | Passes for the color model |
| `EPOCHS` (version 1), `ENHANCE_EPOCHS` (version 2) | 15 | 100 | Passes for the enhancement model |
| `LATENT_SIZE` | 128 | 128 | The size of the feature-extraction bottleneck |
| `NOISE_LEVEL` | 0.1 | 0.1 | The strongest noise added for enhancement |
| `COLOR_TEMPERATURE` | not used | 0.38 | How boldly the color model picks among its 244 colors: lower is more vivid, higher more muted |
| `SEED` | 1337 | 1337 | Makes the data order and the test damage repeatable |
| `SAVE_TO_DRIVE` | on | not used | Copies the trained models to Google Drive. Version 2 saves them in the Kaggle notebook's output |

⏱️ Version 1 took about 14 minutes on one T4: 2.5 minutes for the feature model, 6 for the color model, 4 for the enhancement model, and the rest for loading data and measuring. Version 2 took 131 minutes on two T4s, which train in parallel: the feature model trains on one GPU (48.6 minutes), while the color model (70.7 minutes) and then the enhancement model (60.3 minutes) train on the other.

### The loss curves

The loss is the error a model makes on its training images. Lower means its outputs are closer to the right answers. Each model has its own kind of error, so the charts use different scales.

**Version 1**, measured after every epoch:

![Training loss per epoch for the three models. Feature extraction falls from 0.2078 to 0.0189 over 40 epochs, colorization from 0.0067 to 0.0017 over 30 epochs, and enhancement from 0.0039 to 0.0020 over 15 epochs.](images/loss_curves.svg)

- 🔎 **Feature extraction** falls steeply at first and then keeps improving slowly: from 0.2078 to 0.0189, about 11 times lower, and flattens in the last few epochs.
- 🎨 **Colorization** falls slowly at first, fastest in the middle of the run, and is flat for the last four epochs: from 0.0067 to 0.0017, a quarter of where it started.
- ✨ **Enhancement** learns most of its task in the first two epochs (0.0039 to 0.0026), then settles at 0.0020, nearly flat by the end.

**Version 2**:

![Training loss of the three version 2 models after the first epoch and every 10 epochs. Feature extraction falls from 1.6744 to 0.5175 over 150 epochs, colorization from 4.2401 to 1.5601 over 100 epochs, and enhancement from 0.0883 to 0.0552 over 100 epochs.](images/loss_curves_v2.svg)

The run printed each model's training loss after the first epoch and then every 10 epochs, and the charts show those points. The version 2 losses include more terms than version 1's, such as the class guess and the color scores, so their values do not compare with the version 1 curves.

- 🔎 **Feature extraction** falls fast in the first 10 epochs (1.6744 to 0.8374), slowly through the middle, faster again from epoch 100 to 140 as the learning rate falls, and is flat for the last 10 epochs (0.5189 to 0.5175).
- 🎨 **Colorization** falls steadily for the first 60 epochs and flattens over the last 20 (1.5941 to 1.5601), a little over a third of where it started.
- ✨ **Enhancement** learns most of its task in the first 10 epochs (0.0883 to 0.0621), then improves slowly to 0.0552, unchanged over the last 10.

The curves show training error only. The test results in sections 2 to 4 and 7 come from the 10,000 CIFAR-10 test images, and those of background removal from the 3,669 test photos of the Oxford-IIIT Pet Dataset. The models never train on them.

## 🖥️ 6. The app

The app runs inference: it uses the trained models on new images, and no training happens in it. `app.py` loads the three trained models from `weights/autoencoders.pt`, using the same model code as the notebook (`autoencoder_models.py`). The page offers the three capabilities as options. For the chosen one, it processes every selected AI-generated sample or uploaded image and shows each result in its own panel. Any image, a sample or an upload, is cropped to a centered square and resized to 32×32 pixels, because the models only work at the size they were trained on. The input image itself is never changed: every result is computed from a copy.

- **🔎 Feature extraction:** the classifier gives its three most likely classes from the image's 128 numbers, which the app also lists. Each answer is averaged over 10 views of the image: the image and its mirror image, and four shifts of 2 pixels of each. This test-time averaging raised recognition from 89.4% to 91.0% on the CIFAR-10 test images, and from 14 to 16 of the 18 AI-generated samples, measured with the same trained weights. The model always chooses among its 10 CIFAR-10 classes, even for an image that shows none of them. The five closest samples are the samples of the recognized class, by file name, ranked by cosine similarity between their 128 numbers and the chosen image's. If no sample has that class, all samples are searched.

  <p align="center"><img src="images/app_features.png" width="860" alt="The app's feature extraction view: an AI-generated red car recognized as automobile at 100%, its three most likely classes and its two closest samples"></p>

  *The app's feature extraction view, running on a laptop CPU. The car is recognized as an automobile at 100%, and its two closest samples are the other two automobiles, with similarities of 0.69 and 0.39. The samples are AI-generated. The classes and scores are the model's actual output.*
- **🎨 Grayscale to color:** the model receives only the brightness. For a color image, the app also shows the true colors with the PSNR and color strength used in the notebook. An image whose three color channels are equal is treated as grayscale and shown without a comparison.

  <p align="center"><img src="images/app_colorization.png" width="860" alt="The app's grayscale-to-color view: the grayscale input, the colorized result and the true colors for three AI-generated samples, with PSNR and color strength"></p>

  *The app's grayscale-to-color view, running on a laptop CPU. The colors raise the PSNR for the cat from 23.1 to 23.9 dB and for the dog from 17.0 to 20.3 dB. The red car stays gray, because brightness alone does not show that a car is red. The samples are AI-generated. The colorized images and the scores are the model's actual output.*
- **✨ Image enhancement:** the app damages a copy of each image with the notebook's method, a blur followed by random noise, and then repairs it, showing the damaged copy, the repair and the original side by side. Four controls set the damage:

  | Control | What it does |
  |---|---|
  | *My images are already noisy or blurred* | Off: the app damages a copy, repairs it and measures the repair against the original. On: it repairs each image as it is, with no damage added. There is no clean original to compare with, so no scores are shown. |
  | *Blur (pixels)* | The strength of the Gaussian blur, from 0.5 to 1.5 pixels. Higher values spread each pixel further into its neighbors and soften edges more. |
  | *Noise* | The strength of the random noise, as a standard deviation from 0 to 0.10 on a brightness scale of 0 to 1. At 0.10, a typical pixel changes by about a tenth of the full brightness range. |
  | *Seed* | The damage includes random noise, and the seed is the number that picks that noise. The same seed and settings give the same damaged copy again, so changing only the blur or only the noise shows exactly what that control does to the repair. A new seed gives a new noise pattern of the same strength. |

  The blur and noise sliders stop at the training range, because the model was not trained on stronger damage and its repairs outside that range are not meaningful.

  🎲 Only image enhancement has a seed. Recognition and colorization have no random steps, so they give the same result for the same image every time.

  <p align="center"><img src="images/app_enhancement.png" width="700" alt="The app's image enhancement view: the controls, then a damaged copy, the repair and the original for three AI-generated samples, with PSNR and SSIM"></p>

  *The app's image enhancement view at its default settings (blur 1.0 pixel, noise 0.10, seed 0), running on a laptop CPU. The samples are AI-generated. The repaired images and the scores are the model's actual output.*

The sample images in `samples/` are AI-generated, not photographs: they were created with Stable Diffusion 1.5 at 512×512 pixels, from one plain prompt per image such as "a photo of a red car parked on a city street", and reduced to 32×32 pixels. The 6 photos of cats and dogs for background removal (section 7) were reduced to 256×256 pixels.

## 🆕 7. Version 2

Version 2 keeps the three tasks and the 32×32 CIFAR-10 images, with deeper networks and longer training. 💻 It was trained on Kaggle's two free T4 GPUs, in 131 minutes (section 5). Its notebook is `v2/autoencoder_v2.ipynb`, its app is `v2/app.py`, and [VERSIONS.md](VERSIONS.md) compares its results with version 1. Version 2 also adds a fourth model, which removes the background from photos ([below](#-remove-the-background)).

### 🧱 The building block

All four v2 models are built from residual blocks: two 3×3 convolutions whose result is added to the block's input. Each block learns a correction to what it receives, which keeps a deep network easy to train.

```python
def forward(self, x):
    return F.relu(self.body(x) + self.skip(x))   # body: two convolutions, skip: the input itself
```

### 🔎 Recognize

![Recognize: a 32×32 image goes through the encoder, which halves its size three times, to 128 numbers. A classifier turns them into one of 10 classes, and the same numbers find the 5 most similar images. A decoder, used only in training, redraws the image from the 128 numbers.](images/v2_recognize.svg)

1. The encoder halves the image three times (32 → 16 → 8 → 4) and then sums it up in 128 numbers.
2. The classifier, one linear layer, gives a score for each of the 10 classes from those numbers.
3. The same 128 numbers find similar images: the closest images are those whose numbers point in the most similar direction.
4. In training only, a decoder redraws the image from the 128 numbers, so the numbers describe the whole image and not only its class. Training adds the two errors with equal weight: `redrawing error + 1.0 × classification error`.

```python
features = model.encode(image)            # 128 numbers
scores = model.classifier(features)       # a score for each of the 10 classes
```

Result: 95.0% of the 10,000 test images recognized (89.4% in version 1), and 93.3% of the 5 closest matches share the class (85.9%).

<p align="center"><img src="images/cifar10_v2_recognition.png" width="640" alt="Recognition from 128 numbers for each of the 10 CIFAR-10 classes"></p>

Each bar shows how often the model names the right object across the 1,000 test images of one class. Every class is named correctly at least 89% of the time, against 10% for a random guess. Automobiles are the easiest (99%). Cats (89%) and dogs (90%) are the hardest, because CIFAR-10 shows them in similar poses and settings.

### 🎨 Colorize

![Colorize: a grayscale image goes through the encoder and decoder, joined by skip connections, to a score for each of 244 colors at every pixel, which gives the color image. A class guess from the middle is used only in training.](images/v2_colorize.svg)

1. The model receives only the brightness, the L channel of Lab (section 3).
2. A U-Net encoder and decoder process it. Skip connections carry edges straight across from each encoder size to the decoder.
3. Instead of one color per pixel, it gives each pixel a score for each of 244 colors. These are the points of a grid of a and b values, 10 Lab units apart, that occur in the training images.
4. The scores are sharpened and averaged into one color per pixel, which joins the original brightness.
5. In training only, the model also guesses the class from its middle, so its colors suit the object, and rare colors count more in the error, so the model does not settle on a safe grayish brown.

```python
L = to_lab(image)[:, :1]                                  # brightness only
ab = colors_from_bins(colorizer(L), bins, temperature)    # one color per pixel from the 244 scores
color_image = to_rgb(L, ab)
```

Result: stronger colors than version 1 (a color strength of 11.6 against 10.4, with 14.7 for the true images), for 0.2 dB less PSNR. It colors large areas with typical colors best, such as sky, water and grass, and mostly gray or brown subjects least well.

### ✨ Enhance

![Enhance: the image is copied and damaged with blur and noise. The U-Net looks at the damaged copy and predicts a correction for each pixel. The damaged copy is added back to the correction, which gives the repaired image. In training, the repaired image is compared with the original.](images/v2_enhance.svg)

1. A copy of the image is damaged with blur and noise, as in section 4.
2. The U-Net looks at the damaged copy and predicts a change for each pixel.
3. The change is added to the damaged copy. Most of the image is already right, so the model only learns what to fix.
4. In training, the error has three parts: the absolute difference from the original, plus SSIM and an edge term, which compares the differences between neighboring pixels. Both extra parts reward sharp edges.

```python
repaired = (damaged + enhancer(damaged)).clamp(0, 1)
loss = F.l1_loss(out, x) + 0.2 * (1 - ssim) + 0.1 * edge_error
```

The SSIM part is computed in 32-bit numbers. In the 16-bit numbers of mixed precision, its divisions lose too much accuracy for training to stay stable.

Result: the damaged copies improve from 23.0 to 28.6 dB PSNR (28.1 in version 1) and from 0.724 to 0.911 SSIM (0.901).

### 🐾 Remove the background

![Background removal: a photo resized to 128×128 pixels goes through the encoder, which halves its size four times, and the decoder, which grows it back, joined by skip connections. The result is a chance from 0 to 1 for each pixel that it belongs to the animal, which becomes the transparency of the photo at its own size. In training, the error has a per-pixel part and an overlap part, with the border left out.](images/v2_background.svg)

New in version 2, with its own notebook, `v2/background_removal_v2.ipynb`. The model finds the pixels that belong to a cat or a dog, so that everything else can be made transparent. It learned from the [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/): 7,349 photos of 37 breeds of cats and dogs, each with a hand-drawn outline of the animal.

1. Each photo is resized to 128×128 pixels.
2. A U-Net of residual blocks (14.4 million parameters) halves it four times (128 → 64 → 32 → 16 → 8) and grows it back, with skip connections at each size.
3. The last layer gives every pixel a score, and a sigmoid turns it into a chance from 0 to 1 that the pixel belongs to the animal. That chance becomes the transparency: 1 keeps the pixel, and 0 removes it.
4. In the app, the chances are resized back to the photo's own size, so the result keeps the photo's shape.

```python
chance = torch.sigmoid(model(photo_128))                        # 1 x 1 x 128 x 128, from 0 to 1
alpha = F.interpolate(chance, size=(h, w), mode="bilinear")      # back to the photo's own size
cut_out = torch.cat([photo, alpha], dim=1)                       # RGBA: the background becomes transparent
```

**The outlines.** Each photo comes with a *trimap*, which marks every pixel as animal, background or border. The border is a thin band along the edge where the exact line is uncertain, so it is left out of training and measuring.

**The training.** The error has two parts. A per-pixel part (binary cross-entropy) checks each pixel's chance, and an overlap part (Dice) compares the predicted animal with the true one as a whole, so a small animal counts as much as a large one. Each batch is varied on the GPU: a random zoom, shift, small rotation and mirror image, applied to the photo and its outline together, and changes in brightness, contrast and color. 368 of the 3,680 training photos are kept aside, and the epoch with the best overlap on them is kept, which was epoch 95 of 100. Training took 26 minutes on one T4 GPU.

```python
loss = per_pixel_error + (1 - overlap)      # both on animal and background pixels, not on the border
```

Result: on the 3,669 test photos, the predicted animal overlaps the true outline by 94.5% on average (IoU), and 98.1% of the pixels are marked correctly. Marking every pixel as the animal gives an IoU of 34.5%.

### 🖥️ The version 2 app

`v2/app.py` has the same layout and controls as the version 1 app (section 6) and loads `weights/v2/autoencoders_v2.pt`, plus `weights/v2/background_remover_v2.pt` for background removal. It offers each capability whose weights are present.

<p align="center"><img src="images/app_v2_features.png" width="860" alt="The version 2 app's feature extraction view: an AI-generated car recognized as automobile, its three most likely classes and its closest samples"></p>

*Feature extraction, running on a laptop CPU. The car is recognized as an automobile at 89%, and its closest samples are the other two automobiles, both with a similarity of 0.99. The samples are AI-generated. The classes and scores are the model's actual output.*

<p align="center"><img src="images/app_v2_colorization.png" width="860" alt="The version 2 app's grayscale-to-color view: the grayscale input, the colorized result and the true colors for three AI-generated samples, with PSNR and color strength"></p>

*Grayscale to color, running on a laptop CPU, for three samples with typical colors, where the model does well. The colors raise the PSNR for the dog from 17.0 to 21.1 dB, for the ship from 19.4 to 28.6 dB and for the truck from 17.5 to 21.5 dB. The samples are AI-generated. The colorized images and the scores are the model's actual output.*

<p align="center"><img src="images/app_v2_enhancement.png" width="700" alt="The version 2 app's image enhancement view: the controls, then a damaged copy, the repair and the original for three AI-generated samples, with PSNR and SSIM"></p>

*Image enhancement at the default settings (blur 1.0 pixel, noise 0.10, seed 0), running on a laptop CPU. For the car, the repair raises the PSNR from 17.3 to 20.5 dB and the SSIM from 0.673 to 0.829. The samples are AI-generated. The repaired images and the scores are the model's actual output.*

<p align="center"><img src="images/app_v2_background.png" width="700" alt="The version 2 app's background removal view: an AI-generated cat and dog, each with its background made transparent and its outline, and a button to download the result"></p>

*Background removal, running on a laptop CPU, for two AI-generated samples, about 70 milliseconds each. A button downloads each result as a PNG with a transparent background. The cut-outs and outlines are the model's actual output.*

### 🌍 Beyond CIFAR-10

Four more AI-generated images in `samples/` lie outside the 10 classes: tulips, a bowl of fruit, a mountain lake and a hot air balloon. They were made the same way as the other samples, from plain prompts such as "a photo of a colorful hot air balloon in the sky", and reduced to 32×32 pixels.

<p align="center"><img src="images/beyond_cifar10_v2.png" width="400" alt="Image enhancement on four AI-generated images of tulips, a bowl of fruit, a mountain lake and a hot air balloon: each original, a lightly damaged copy and its repair, and a strongly damaged copy and its repair, with PSNR before and after"></p>

In short, recognition and colorization depend on *what* the picture shows, so they work on the kinds of subjects in CIFAR-10. Enhancement depends on *how* the picture is damaged, so it works on any subject.

- ✨ **Enhance: it learned what damage looks like, not what objects look like.** Noise and blur look the same on a car, a flower or a lake, so a model trained to remove them works on any subject. After light damage (blur 0.5 pixel, noise 0.03), the repairs keep sharp edges and gain 1.3 to 6.0 dB of PSNR, with SSIM from 0.77–0.95 to 0.96–0.98. The strongest training damage (blur 1.0 pixel, noise 0.10) erases fine detail at 32×32 pixels, and erased detail cannot come back, so those repairs come out smooth. They still gain 2.7 to 8.8 dB, with SSIM from 0.36–0.64 to 0.78–0.93.
- 🔎 **Recognize: it only knows 10 words.** The classifier can only answer with one of its 10 classes, so it picks the closest one. It calls the balloon a bird (89%) and the lake an airplane (84%): in CIFAR-10, a large patch of sky usually comes with a bird or an airplane. Its low scores for the tulips (30%) and the fruit (37%) show that nothing fits well.
- 🎨 **Colorize: it colors from memory.** A grayscale image tells only how bright each spot is, not its color. The model fills in the colors it remembers from its training images, such as blue sky, green grass and brown animals. It has never seen a purple tulip or an orange, so it cannot know their colors and leaves them mostly gray or guesses wrong. Sky and water in the lake picture come out roughly right, because CIFAR-10 has plenty of both.

The noise uses fixed seeds (0 to 3 from left to right), so every run draws the same damaged copies.

## 📖 Glossary

- **Epoch:** one pass over all training images.
- **Bottleneck:** the narrowest point between encoder and decoder, here the 128 numbers.
- **Feature vector (embedding):** the 128 numbers the encoder produces for one image. Each is a continuous value, and together they describe the whole image. They are not tokens: a token is one discrete unit from a fixed vocabulary, such as a word piece in a language model, and a model processes a sequence of them.
- **PSNR (peak signal-to-noise ratio):** a measure of how close an image is to the original, in decibels. Higher is closer, and each 3 dB means roughly half the squared error.
- **SSIM (structural similarity):** a measure from 0 to 1 of how well structure and edges match the original. Higher is better.
- **Skip connection:** a direct link from an encoder step to the decoder step of the same size.
- **Residual block:** a few layers whose result is added to their own input, so they learn a correction rather than a whole new output.
- **Linear classifier:** a classifier that can only separate classes with straight boundaries, so it scores well only if the features already separate them.
- **Segmentation:** marking each pixel of an image with what it shows, here animal or background.
- **Trimap:** an outline that marks each pixel as animal, background or the uncertain border between them.
- **IoU (intersection over union):** the pixels that both the model and the true outline mark as the animal, divided by the pixels that either marks. 100% is a perfect match.

## 📜 References

The datasets, the image generator and the libraries, with their licenses, and the papers behind the methods are listed in [REFERENCES.md](REFERENCES.md).
