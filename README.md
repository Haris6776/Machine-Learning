# Stanford Cars with PyTorch

[Open the classification notebook](stanford_cars.ipynb) to see how a small convolutional network and a fine-tuned ResNet-18 classify photos into 196 vehicle categories. Each prediction ranks five possible labels for the entire image.

## Recorded result

ResNet-18 reached **76.64% top-1 validation accuracy** after restoring the checkpoint with the lowest validation loss in a 20-epoch run. A stratified split of the 8,144 training images placed 6,509 in training and 1,635 in validation. Both subsets contain all 196 classes. The validation set guided checkpoint selection, so this score does not measure performance on the official test set.

## Run locally

1. In a Python 3.12 environment, run `python -m pip install -r requirements.txt`.
2. Place the Stanford Cars training photos in `images/train/` and the annotations at `images/cars_train_annos.mat`. Place `cars_meta.mat` in `images/` for offline class names. Otherwise the notebook retrieves the label mapping from [Hugging Face](https://huggingface.co/datasets/tanganke/stanford_cars).
3. Run `jupyter lab` from this directory and open `stanford_cars.ipynb`. Run the cells in order. ResNet-18 downloads ImageNet weights on first use unless cached. A CUDA GPU is recommended for training.
4. Replace `images/train/00001.jpg` in the last cell with a new photo to try the trained model. The included path demonstrates inference on a dataset image.

Images, annotations and trained weights stay local. Training writes the model weights to `car_model_1.pth` and `car_model_2.pth`.

## Learning notebooks

These exercises follow Daniel Bourke's [Learn PyTorch](https://www.learnpytorch.io/) course.

- [Tensor fundamentals](00_fundamentals.ipynb) covers shapes, matrix multiplication and device placement.
- [Training workflow](01_workflow.ipynb) explores linear regression, evaluation and saving weights.
- [Classification](02_classification.ipynb) starts with synthetic circles and a train/test split. This exercise is in progress.
