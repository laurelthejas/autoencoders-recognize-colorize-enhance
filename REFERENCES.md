# References

The code and documentation in this repository are covered by the MIT license in [LICENSE](LICENSE). The datasets, the image generator and the libraries below keep their own licenses. The papers at the end describe the published methods this repo builds on.

## CIFAR-10

- **Source:** [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html), by Alex Krizhevsky, Vinod Nair and Geoffrey Hinton, described in *Learning Multiple Layers of Features from Tiny Images* (Krizhevsky, 2009).
- **Use:** downloaded at run time from its [Hugging Face copy](https://huggingface.co/datasets/uoft-cs/cifar10) to train and test the models. It is not stored in this repository.
- **Citation:** the report above, as its authors request.
- **Figures:** the results come from its 10,000 test images, and every photo shown is an AI-generated sample from `samples/` or a model's output for one.

## Oxford-IIIT Pet Dataset

- **Source:** [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/), by Omkar M. Parkhi, Andrea Vedaldi, Andrew Zisserman and C. V. Jawahar, described in *Cats and Dogs* (Parkhi et al., 2012).
- **Use:** downloaded at run time by `v2/background_removal_v2.ipynb` to train and test the background removal model. It is not stored in this repository, and the notebook saves none of its photos.
- **License:** [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The copyright of each photo remains with its owner.

## Stable Diffusion 1.5

- **Source:** [Stable Diffusion 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5), by CompVis, Stability AI and Runway.
- **Use:** created the AI-generated sample images in `samples/`, including the cat and dog photos for background removal, which the figures and the apps use. They are not photographs.
- **License:** CreativeML OpenRAIL-M.

## Libraries

PyTorch, scikit-learn, scikit-image, matplotlib and Streamlit, used by the notebooks and the apps, keep their own licenses.

## Papers

- Alex Krizhevsky. *Learning Multiple Layers of Features from Tiny Images.* Technical report, University of Toronto, 2009. The report describing CIFAR-10, created by Alex Krizhevsky, Vinod Nair and Geoffrey Hinton.
- Lei Le, Andrew Patterson and Martha White. *Supervised Autoencoders: Improving Generalization Performance with Unsupervised Regularizers.* NeurIPS 2018. The method behind the feature extraction: an autoencoder trained to rebuild images and predict their class together.
- Kaiming He, Xiangyu Zhang, Shaoqing Ren and Jian Sun. *Deep Residual Learning for Image Recognition.* CVPR 2016. The residual blocks in all four version 2 models.
- Richard Zhang, Phillip Isola and Alexei A. Efros. *Colorful Image Colorization.* ECCV 2016. Colorization as scores over color bins, with rare colors weighted more, as in version 2.
- Omkar M. Parkhi, Andrea Vedaldi, Andrew Zisserman and C. V. Jawahar. *Cats and Dogs.* CVPR 2012. The paper describing the Oxford-IIIT Pet Dataset, used for background removal.
- Olaf Ronneberger, Philipp Fischer and Thomas Brox. *U-Net: Convolutional Networks for Biomedical Image Segmentation.* MICCAI 2015. The U-Net shape of the color, enhancement and background models.
- Fausto Milletari, Nassir Navab and Seyed-Ahmad Ahmadi. *V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation.* 3DV 2016. The Dice overlap loss used for background removal.
- Hang Zhao, Orazio Gallo, Iuri Frosio and Jan Kautz. *Loss Functions for Image Restoration With Neural Networks.* IEEE Transactions on Computational Imaging, 2017. Absolute error combined with SSIM in the training loss, as in version 2 enhancement.
- Alex Krizhevsky, Ilya Sutskever and Geoffrey E. Hinton. *ImageNet Classification with Deep Convolutional Neural Networks.* NeurIPS 2012. Averaging the answer over flipped and shifted views of an image, as the recognition does.
- Pascal Vincent, Hugo Larochelle, Yoshua Bengio and Pierre-Antoine Manzagol. *Extracting and Composing Robust Features with Denoising Autoencoders.* ICML 2008. Denoising autoencoders, the idea behind the enhancement model.
- Laurens van der Maaten and Geoffrey Hinton. *Visualizing Data using t-SNE.* Journal of Machine Learning Research, 2008. The method behind the map of features in the notebooks.
- Zhou Wang, Alan C. Bovik, Hamid R. Sheikh and Eero P. Simoncelli. *Image Quality Assessment: From Error Visibility to Structural Similarity.* IEEE Transactions on Image Processing, 2004. SSIM, used to measure the enhancement.
- Leslie N. Smith. *A Disciplined Approach to Neural Network Hyper-Parameters: Part 1, Learning Rate, Batch Size, Momentum, and Weight Decay.* Technical report, US Naval Research Laboratory, 2018. The one-cycle learning rate used to train all the models.
