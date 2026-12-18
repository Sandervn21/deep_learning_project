# Detecting military vehicles from radar images

Deep learning project for the MSc Behavioural Data Science, University of Amsterdam (December 2026).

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

## Reference

Chen, S., Wang, H., Xu, F., & Jin, Y.-Q. (2016). Target classification using deep convolutional networks for SAR images. *IEEE TGRS*, 54(8).