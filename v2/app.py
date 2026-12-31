"""Streamlit app for the v2 autoencoders: feature extraction, grayscale to color, image enhancement and background removal.

Run it from the main folder: streamlit run v2/app.py
"""
import io
import os
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image

import autoencoder_models as am

ROOT = Path(__file__).resolve().parent.parent   # the main folder
CHECKPOINT = Path(os.environ.get("CHECKPOINT", ROOT / "weights" / "v2" / "autoencoders_v2.pt"))
REMOVER = Path(os.environ.get("REMOVER", ROOT / "weights" / "v2" / "background_remover_v2.pt"))
SAMPLES = Path(os.environ.get("SAMPLES", ROOT / "samples"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SHOWN = 160   # display size in pixels for the 32 x 32 images
LARGEST = 512   # background removal keeps each photo's shape, up to this many pixels on the longest side
PET = "pet_"   # file names of the larger cat and dog samples for background removal start with this

FEATURES, COLOR, ENHANCE = "🔎 Feature extraction", "🎨 Grayscale to color", "✨ Image enhancement"
BACKGROUND = "🐾 Background removal"
SAMPLE_SOURCE, UPLOAD_SOURCE = "AI-generated samples", "Upload images"
DESCRIPTIONS = {
    FEATURES: "A residual encoder turns each image into 128 numbers that describe its content, a feature vector. "
              "They are used to recognize the object and to find the samples with the most similar content.",
    COLOR: "The model receives only the brightness of each image, which is the grayscale image, and predicts how "
           "likely each of its color bins is for every pixel. The brightness of the output always matches the input.",
    ENHANCE: "The model repairs a noisy, blurred copy of each image. It predicts a correction that is added to the "
             "damaged copy, and learned to keep edges sharp.",
    BACKGROUND: "The model finds the pixels that belong to a cat or a dog and makes the rest transparent. It sees each "
                "photo at 128×128 pixels, and its answer is resized back to the photo's own size.",
}


@st.cache_resource(show_spinner="Loading the models...")
def load_models(path):
    return am.Autoencoders(path, DEVICE)


@st.cache_resource(show_spinner="Loading the background removal model...")
def load_remover(path):
    return am.BackgroundRemover(path, DEVICE)


def load_photo(file):
    # A photo at its own shape, up to LARGEST pixels on the longest side: 1 x 3 x H x W, values 0 to 1.
    # Transparent parts become white and 16-bit images are scaled to 8 bits, as for the other tasks.
    image = am.open_rgb(file, 2 * LARGEST)
    image.thumbnail((LARGEST, LARGEST))
    return torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1)[None].float() / 255


@st.cache_data(show_spinner=False, max_entries=64)
def read_upload(data, full_size=False):
    # Keyed on the file's bytes, so an upload is decoded once, not again after every click.
    return load_photo(io.BytesIO(data)) if full_size else am.load_image(io.BytesIO(data))


def sample_names(pets=False):
    # The 32 x 32 samples for the first three tasks, or the larger cat and dog photos for background removal.
    return sorted(p.name for p in SAMPLES.glob("*.png") if p.name.startswith(PET) == pets)


@st.cache_resource(show_spinner=False)
def sample_features(_models, names):
    # The features of every sample image, computed once, for the similar-images search.
    images = torch.cat([am.load_image(SAMPLES / name) for name in names])
    return images, _models.features(images)


def label(name):
    return Path(name).stem.removeprefix(PET).replace("_", " ")


def sample_class(name):
    # The class is the first part of a sample's file name, such as "cat" in cat_1.png.
    return Path(name).stem.rsplit("_", 1)[0]


def show_row(items):
    # items: (image, caption) pairs, shown side by side.
    for column, (image, caption) in zip(st.columns(len(items)), items):
        column.image(am.to_pil(image, SHOWN), caption=caption, width=SHOWN)


def feature_result(image, name):
    show_row([(image, "input image")])
    probabilities = models.class_probabilities(image)[0]
    st.markdown("**Recognized class**")
    for p, c in zip(*probabilities.topk(3)):
        st.progress(float(p), text=f"{models.class_names[c]}: {p:.0%}")
    st.caption("The model always picks one of its 10 classes, even for an image that shows none of them.")
    with st.expander("The 128 numbers extracted from this image"):
        st.code(" ".join(f"{value:6.2f}" for value in models.raw_features(image)[0].tolist()), language=None)
        st.caption("Each number summarizes part of the image's content. They are learned, so no single number has a "
                   "fixed meaning; together they decide the class and the closest samples.")

    names = sample_names()
    recognized = models.class_names[int(probabilities.argmax())]
    candidates = [i for i, n in enumerate(names) if n != name and sample_class(n) == recognized]
    searched = f"the {recognized} samples"
    if not candidates:
        candidates = [i for i, n in enumerate(names) if n != name]
        searched = "all samples, since none is labeled with the recognized class"
    if candidates:
        st.markdown("**Closest samples**")
        sample_images, sample_feats = sample_features(models, tuple(names))
        similarity = sample_feats[candidates] @ models.features(image)[0]
        order = similarity.argsort(descending=True)[:5].tolist()
        show_row([(sample_images[[candidates[k]]], f"{label(names[candidates[k]])} ({similarity[k]:.2f})")
                  for k in order])
        st.caption(f"Searched {searched}, ranked by how similar their 128 numbers are (cosine similarity, "
                   "1 = the same direction).")


def color_result(image):
    gray, colored = am.grayscale(image), models.colorize(image)
    if am.is_grayscale(image):
        show_row([(gray, "grayscale input"), (colored, "colorized")])
        st.caption(f"Color strength of the colorized image: {am.color_strength(colored):.1f}")
    else:
        show_row([(gray, "grayscale input"), (colored, "colorized"), (image, "true colors")])
        st.caption(f"PSNR against the true colors: grayscale {am.psnr(gray, image):.1f} dB, colorized "
                   f"{am.psnr(colored, image):.1f} dB. Color strength: true {am.color_strength(image):.1f}, "
                   f"colorized {am.color_strength(colored):.1f} (lower means more muted).")


def enhance_result(image, settings, seed):
    if settings is None:
        show_row([(image, "input"), (models.enhance(image), "repaired")])
        return
    blur, noise = settings
    damaged = am.damage(image, blur, noise, seed)
    repaired = models.enhance(damaged)
    show_row([(damaged, "damaged copy"), (repaired, "repaired"), (image, "original")])
    st.caption(f"PSNR: damaged {am.psnr(damaged, image):.1f} dB, repaired {am.psnr(repaired, image):.1f} dB. "
               f"SSIM: damaged {am.ssim(damaged, image):.3f}, repaired {am.ssim(repaired, image):.3f} "
               "(higher is closer to the original).")


def to_image(x):
    # 1 x C x H x W tensor, values 0 to 1, to a PIL image (RGB, or RGBA with 4 channels).
    array = (x[0].clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    return Image.fromarray(array, "RGBA" if array.shape[2] == 4 else "RGB")


def checkerboard(h, w, square=12):
    # The gray and white squares that show where an image is transparent.
    y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    return torch.where((y // square + x // square) % 2 == 0, 0.8, 1.0).expand(1, 3, h, w)


def background_result(image, title, number):
    alpha = remover.alpha(image)
    shown = image * alpha + checkerboard(*image.shape[-2:]) * (1 - alpha)
    for column, (picture, caption) in zip(st.columns(3), ((image, "input photo"), (shown, "background removed"),
                                                          (alpha.expand(1, 3, -1, -1), "the animal's outline"))):
        column.image(to_image(picture), caption=caption, width="stretch")   # each image fits its column
    png = io.BytesIO()
    to_image(torch.cat([image, alpha], dim=1)).save(png, format="PNG")
    st.download_button("Download with a transparent background (PNG)", png.getvalue(),
                        file_name=f"{Path(title).stem.split(' (')[0].replace(' ', '_')}_no_background.png",
                        mime="image/png", key=f"download_{number}")
    st.caption(f"The image is {image.shape[-1]}×{image.shape[-2]} pixels. White in the outline means the animal, "
               "black the background, and gray an uncertain pixel.")


st.set_page_config(page_title="Autoencoders v2", page_icon="🧩", layout="wide")
st.title("🧩 Autoencoders v2")
st.caption("Autoencoders trained from random weights: three on CIFAR-10 (32×32 color images), and one on "
           "photos of cats and dogs that removes the background. For the first three, every image is resized to "
           "32×32 pixels, the size those models were trained on, and shown enlarged, with each pixel drawn as a small "
           "square. The input images themselves are never changed.")

has_model, has_remover = CHECKPOINT.exists(), REMOVER.exists()
models = remover = None
if has_model:
    models = load_models(str(CHECKPOINT))
if has_remover:
    remover = load_remover(str(REMOVER))

with st.sidebar:
    st.header("ℹ️ About")
    st.caption(f"Device: {torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'CPU'}")
    if models:
        st.caption("Models: loaded")
        st.caption("The models know 10 classes: " + ", ".join(models.class_names))
    else:
        st.caption("Models: not found")
    st.caption(f"Background removal: {'loaded' if remover else 'not found'}")
    if remover:
        st.caption("Trained on the Oxford-IIIT Pet Dataset, photos of cats and dogs.")
        if "iou_per_photo" in remover.results:
            st.caption(f"On {remover.results['test_photos']:,} test photos, the outline overlaps the true outline "
                       f"by {remover.results['iou_per_photo']:.1%} on average (IoU).")
    st.caption("The samples in `samples/` are AI-generated with Stable Diffusion 1.5, not photographs.")


def relative(path):
    return path.relative_to(ROOT) if path.is_relative_to(ROOT) else path


if not (has_model or has_remover):
    st.warning(f"Trained models not found at `{relative(CHECKPOINT)}` or `{relative(REMOVER)}`. "
               "See the README for how to add them.")
    st.stop()

capabilities = ([FEATURES, COLOR, ENHANCE] if has_model else []) + ([BACKGROUND] if has_remover else [])
capability = st.radio("Choose a capability", capabilities, horizontal=True)
st.write(DESCRIPTIONS[capability])

enhance_settings, seed = None, 0
if capability == ENHANCE:
    already_damaged = st.toggle("My images are already noisy or blurred",
                                help="Off: the app damages a copy of each image, then repairs it. "
                                     "On: the app repairs each image as it is.")
    if not already_damaged:
        left, middle, right = st.columns(3)
        blur = left.slider("Blur (pixels)", 0.5, 1.5, 1.0, step=0.1, help="The training range was 0.5 to 1.5.")
        noise = middle.slider("Noise", 0.0, models.noise_level, models.noise_level, step=0.01,
                              help=f"The standard deviation of the noise. The training range was 0 to {models.noise_level}.")
        seed = int(right.number_input("Seed", min_value=0, value=0, step=1, help="The same seed gives the same noise."))
        enhance_settings = (blur, noise)

st.divider()
source = st.radio("Images", [SAMPLE_SOURCE, UPLOAD_SOURCE], horizontal=True)
chosen = []   # (image, sample file name or None, title)
pets = capability == BACKGROUND
if source == SAMPLE_SOURCE:
    names = sample_names(pets)
    if not names:
        st.info("No sample images found in `samples/`. Choose *Upload images* instead.")
    starts = ("cat_1", "dog_1") if pets else ("automobile_1", "cat_1", "dog_1")
    defaults = [label(n) for n in names if Path(n).stem.removeprefix(PET) in starts]
    picked = st.multiselect("AI-generated samples", [label(n) for n in names], default=defaults, key=f"samples_{pets}")
    for n in names:
        if label(n) in picked:
            image = load_photo(SAMPLES / n) if pets else am.load_image(SAMPLES / n)
            chosen.append((image, n, f"{label(n)} (AI-generated sample)"))
else:
    how = (f"Each keeps its shape, up to {LARGEST} pixels on the longest side." if pets else
           "Each is cropped to a square and resized to 32×32 pixels.")
    files = st.file_uploader(f"Your images (PNG, JPG or WebP). {how}",
                             type=["png", "jpg", "jpeg", "webp"], accept_multiple_files=True)
    for file in files or []:
        try:
            chosen.append((read_upload(file.getvalue(), pets), None, file.name))
        except Exception:                             # a broken, wrongly named or far too large file
            st.warning(f"{file.name} could not be read as an image, so it is skipped.")

if not chosen:
    st.info("Choose at least one image.")
for number, (image, name, title) in enumerate(chosen):
    with st.container(border=True):
        st.subheader(title)
        if capability == BACKGROUND:
            background_result(image, title, number)
        elif capability == FEATURES:
            feature_result(image, name)
        elif capability == COLOR:
            color_result(image)
        else:
            enhance_result(image, enhance_settings, seed)
