# Landmark classification and tagging for social media

A PyTorch project from the Udacity deep learning nanodegree. Given a photo, name the landmark in it out of 50 classes. I did it twice: once with a CNN I wrote from scratch, then again with transfer learning, to see the difference on the same data.

## The two models

**From scratch.** Five convolutional blocks going 32, 64, 128, 256 and 512 filters, then fully connected layers from 512x7x7 down to 1024, 512 and 50 classes, with dropout 0.7.

**Transfer learning.** A pretrained ResNet18 with the last layer replaced for 50 classes.

Both are trained in notebooks with the training, validation and optimisation code in `src/`, then exported with TorchScript so the app can load them without the class definitions.

## What is in here

- `cnn_from_scratch.ipynb` - the from-scratch run: data visualisation, the model, training, confusion matrix, export
- `transfer_learning.ipynb` - the ResNet18 run, same steps
- `app.ipynb` - a small widget app that loads an exported model and classifies an uploaded image
- `src/model.py` - `MyModel`, the from-scratch CNN
- `src/transfer.py` - the ResNet18 model builder
- `src/train.py` - `train_one_epoch`, `valid_one_epoch` and `optimize`, which saves the best checkpoint
- `src/data.py` - dataloaders and augmentation
- `src/optimization.py` - loss and optimizer
- `src/predictor.py` - the `Predictor` wrapper used for exported models
- `src/create_submit_pkg.py` - packs the notebooks and code into a submission archive
- `static_images/`, `app.html` - assets and the app exported to HTML

## Running it

```
pip install -r requirements.txt
jupyter notebook cnn_from_scratch.ipynb
```

The notebooks expect the landmark dataset in the location the course provides. A GPU is worth it here; the from-scratch model takes a long time on CPU.

## Note

The project brief, the dataset and the starter code layout are Udacity's, and the notebooks still contain the exercise instructions. The model definitions, the training and validation loops, the optimisation step and the exported models are mine. No license is asserted over the course material.
