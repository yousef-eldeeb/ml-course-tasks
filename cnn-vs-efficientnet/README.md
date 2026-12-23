# CNN from scratch vs pretrained EfficientNet-B0 on Fashion-MNIST

Course task: train a convolutional network on an image dataset, load a pretrained model
(EfficientNet-B0), compare the two on the same test images.

## Result

| Model | Test accuracy | Correct of 5000 |
|---|---|---|
| CNN from scratch (6 epochs) | **91.20%** | 4560 |
| EfficientNet-B0, frozen + linear head | **89.34%** | 4467 |

The from-scratch CNN is ahead by **+1.86 percentage points**, which is
**93 more correct images** out of 5000.

![accuracy comparison](figures/accuracy_comparison.png)

## What was done

**Dataset.** Fashion-MNIST, 60,000 training images and 10,000 test images, 28x28 grayscale,
10 clothing classes. A fixed seeded slice of 5,000 test images is the evaluation set for both
models, so the two numbers are measured on exactly the same images.

**Model 1 - CNN from scratch.** Two convolution blocks (32 and 64 filters, batch norm, ReLU,
2x2 max pooling), then a 128-unit dense layer with dropout and a 10-way softmax. 421,834
parameters, random initialisation, Adam at 1e-3, 6 epochs over the full training set.
About 6 minutes on one CPU core.

**Model 2 - pretrained EfficientNet-B0.** ImageNet weights, classifier removed, every backbone weight
frozen. Each 28x28 grayscale image is repeated across three channels and upsampled to
96x96, then normalised with the ImageNet mean and standard deviation.
The 1280-dimensional pooled output is used as a feature vector, and a linear head
(Adam, 20 epochs) is fitted on the same 60,000 training images. The backbone
never sees a Fashion-MNIST label.

**Why a linear head.** With the backbone frozen, a linear probe is the honest way to ask what the
pretrained features already contain. Fine-tuning would blur the comparison, because then both models
would be learning on Fashion-MNIST.

## Training curves

![training curves](figures/training_curves.png)

Train accuracy passes 94% while test accuracy settles near 91.2%, so the
gap at the end is mild overfitting, held back by the dropout layer and the small capacity.

## Confusion matrices

| From-scratch CNN | Frozen EfficientNet-B0 |
|---|---|
| ![cnn](figures/confusion_matrix_cnn.png) | ![effnet](figures/confusion_matrix_efficientnet.png) |

## Per-class accuracy

| Class | CNN from scratch | EfficientNet-B0 (frozen) |
|---|---|---|
| T-shirt/top | 85.7% | 81.5% |
| Trouser | 99.4% | 98.2% |
| Pullover | 87.3% | 82.9% |
| Dress | 88.0% | 90.4% |
| Coat | 87.0% | 81.5% |
| Sandal | 99.4% | 97.1% |
| Shirt | 75.1% | 73.4% |
| Sneaker | 95.7% | 94.1% |
| Bag | 98.8% | 98.8% |
| Ankle boot | 96.5% | 96.5% |

Both models find Trouser, Sandal, Sneaker and Bag easy and struggle on the Shirt / T-shirt / Pullover
triangle, which is the known hard part of this dataset: those three classes overlap heavily in a
28x28 grayscale image.

## Why the small model wins

The CNN has seen 60,000 labelled Fashion-MNIST examples, so its filters are shaped by this exact data
at this exact resolution. The frozen EfficientNet brings strong generic ImageNet features, but its
backbone cannot adapt to grayscale 28x28 clothing and the linear head can only reweight what those
features already encode. A pretrained model is not automatically better; it is better when the target
data looks like the data it was pretrained on, or when it is allowed to fine-tune.

## Files

```
cnn_vs_efficientnet.ipynb            training and comparison notebook, with outputs
README.md                            this file
results.json                         exact metrics, per-class accuracy, training history
figures/training_curves.png          loss and accuracy per epoch
figures/confusion_matrix_cnn.png     CNN confusion matrix
figures/confusion_matrix_efficientnet.png  EfficientNet confusion matrix
figures/accuracy_comparison.png      overall and per-class comparison
figures/samples.png                  one sample per class
requirements.txt                     dependencies
```

## Running it

```bash
pip install -r requirements.txt
jupyter notebook cnn_vs_efficientnet.ipynb
```

Run the notebook top to bottom. Fashion-MNIST downloads automatically into `data/`, and the
EfficientNet weights download on first use. Seeds are fixed (`SEED = 42`), so the numbers are stable
on the same hardware; a different machine or a GPU run can move the last digit or two. The reported
run was done on one CPU core, which is why the EfficientNet input was kept at
96x96 rather than the native 224x224; on a GPU you can raise
`EF_SIZE` for a slightly stronger baseline.
