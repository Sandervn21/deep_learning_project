# Detecting military vehicles from radar images

Project for the course Deep Learning in Python, MSc Behavioural Data Science, University of Amsterdam (December 2026).

**Authors:** Dirkje Cox and Sander van Nieuwenhuijzen

## About

We train a convolutional network (A-ConvNets, Chen et al., 2016) to classify 10 types of military vehicles in SAR radar images from the public MSTAR dataset. We then test whether the network looks at the vehicle or at the ground around it, and compare it with a general chatbot (Claude Sonnet 5.5).

## Where to find the explanation

The full explanation of the project is in the Jupyter notebook **`notebook.ipynb`**. It covers the data, the model, the experiments, the results and the discussion, with the code needed to reproduce them.

## How to run

1. Clone this repository.
2. Install the required packages (see the first cells of the notebook).
3. Add the MSTAR data as described in the notebook.
4. Open the notebook and run the cells from top to bottom.

## Note on the result files

The final A-ConvNets model was trained with `src/model_new.py`; its results are `results/aconvnet_afrl.json` and `results/training_curves.png`. ResNet-18 was trained on a T4 GPU in Google Colab, because training on a laptop took too long, and its output was uploaded by hand. An earlier, incorrect ResNet-18 run produced files with the same names, so the Colab files were renamed `results/resnet18_pre_up1_s0_correct.json` and `results/resnet18_pre_up1_s0_curves_correct.png`. Running `src/train_resnet18.py` again writes files without `_correct` in the name.

## Sources for code and ideas

- **A-ConvNets** (architecture and training set-up): Chen et al. (2016) and their original Caffe code, [github.com/fudanxu/MSTAR-AConvNet](https://github.com/fudanxu/MSTAR-AConvNet). We re-implemented it in Keras (`src/model_new.py`).
- **ResNet-18**: architecture of He et al. (2016); ImageNet weights from the KerasHub preset `resnet_18_imagenet` (`src/train_resnet18.py`).
- **Grad-CAM**: method of Selvaraju et al. (2017); `src/gradcam_afrl.py` computes it with `tf.GradientTape`, the usual Keras approach.
- **Noise test**: the set-up of Chen et al. (2016, Fig. 4 and Table III) (`src/noise_test.py`).
- **Confidence interval** in section 3.2 of the notebook: Wilson score interval (Wilson, 1927).
- **Data**: MSTAR public targets, U.S. Air Force Research Laboratory.
- **AI assistance**: most code and part of the text were written with help of Claude (Anthropic). Section 7 of the notebook describes how, and lists the chats.

## Reference

Chen, S., Wang, H., Xu, F., & Jin, Y.-Q. (2016). Target classification using deep convolutional networks for SAR images. *IEEE TGRS*, 54(8).