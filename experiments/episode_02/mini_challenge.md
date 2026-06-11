# Episode 2 Challenge Solution — Building `inference_transforms`

In Episode 2, we created two preprocessing pipelines:

* `train_transforms` for training data
* `val_transforms` for validation data

Now we need to think about a third scenario: **making predictions on completely new images after our model has been trained**.

Suppose a user uploads this image:

```text
golden_retriever.jpg
```

Our model should classify it as either:

```text
Cat
Dog
```

Before the image reaches the model, it must go through preprocessing. The question is: **Should this preprocessing look like training or validation?**

To answer this, let's examine each transformation carefully.

---

# Should Inference Use Random Flips?

During training, we used:

```python
transforms.RandomHorizontalFlip()
```

This augmentation helped the model generalize because the same dog could appear facing either direction.

However, during inference, we are no longer trying to teach the model.

We are trying to obtain a **stable and reproducible prediction**.

Imagine predicting the same image twice:

```text
Prediction 1:
Dog (98%)

Prediction 2:
Dog (91%)

Prediction 3:
Cat (60%)
```

These inconsistent results could happen because the image is randomly flipped each time.

Inference should always produce the same output for the same input.

Therefore:

```text
RandomHorizontalFlip → NO
```

---

# Should Inference Use Random Rotations?

During training, we used:

```python
transforms.RandomRotation(15)
```

This helped the model learn robustness to slightly rotated images.

Again, inference has a different goal.

If we randomly rotate an image during prediction, the model will see a different version of the image every time.

The prediction should depend on the user's image, not on random modifications introduced during inference.

Therefore:

```text
RandomRotation → NO
```

---

# Should Inference Use Random Crops?

During training, we used:

```python
transforms.RandomCrop(224)
```

This exposed the model to different parts of images.

However, during inference, random cropping introduces unpredictability.

Different crops may contain different amounts of the object.

For example:

```text
Crop 1:
Entire dog visible

Crop 2:
Only the dog's tail visible

Crop 3:
Mostly background
```

We want deterministic preprocessing.

Therefore:

```text
RandomCrop → NO
```

Instead, we should use:

```python
transforms.CenterCrop(224)
```

This consistently extracts the center portion of the image.

---

# Should Inference Use ColorJitter?

Training used:

```python
transforms.ColorJitter(...)
```

This simulated different lighting conditions.

Again, inference should preserve the original image.

If we change brightness or contrast during prediction, the model may receive altered information.

Therefore:

```text
ColorJitter → NO
```

---

# Should Inference Use Resizing?

The answer is **yes**.

Our model expects images with a specific input size.

For ResNet18, images typically need to become:

```text
224 × 224
```

or follow the common pipeline:

```text
Resize → CenterCrop → 224 × 224
```

Without resizing, the model could receive incompatible image dimensions.

Therefore:

```text
Resize → YES
```

---

# Should Inference Use ToTensor?

The answer is **yes**.

PyTorch models work with tensors, not image files.

We must convert:

```text
PIL Image
```

into:

```text
PyTorch Tensor
```

using:

```python
transforms.ToTensor()
```

Therefore:

```text
ToTensor → YES
```

---

# Should Inference Use Normalization?

The answer is **absolutely yes**.

During training, the model learned from normalized images.

For example:

```python
transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225]
)
```

If we skip normalization during inference, the model will receive data with a different distribution than what it saw during training.

This usually leads to worse predictions.

A useful rule is:

> Whatever normalization is used during training must also be used during validation and inference.

Therefore:

```text
Normalize → YES
```

---

# Should Inference Behave More Like Training or Validation?

Inference should behave much more like **validation**.

Let's compare them.

| Transformation       | Training | Validation | Inference |
| -------------------- | -------: | ---------: | --------: |
| Resize               |      Yes |        Yes |       Yes |
| CenterCrop           |       No |        Yes |       Yes |
| RandomCrop           |      Yes |         No |        No |
| RandomHorizontalFlip |      Yes |         No |        No |
| RandomRotation       |      Yes |         No |        No |
| ColorJitter          |      Yes |         No |        No |
| ToTensor             |      Yes |        Yes |       Yes |
| Normalize            |      Yes |        Yes |       Yes |

Inference and validation share the same philosophy:

```text
Provide stable, deterministic input to the model.
```

Training has a different philosophy:

```text
Introduce variability to improve generalization.
```

---

# Building `inference_transforms`

Open:

```text
src/data/transforms.py
```

Add the following pipeline:

```python
from torchvision import transforms


inference_transforms = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])
```

---

# Understanding the Inference Pipeline

The image first goes through:

```python
transforms.Resize((256, 256))
```

This ensures a consistent size.

Next:

```python
transforms.CenterCrop(224)
```

extracts the central region in a deterministic manner.

Then:

```python
transforms.ToTensor()
```

converts the image into a PyTorch tensor.

Finally:

```python
transforms.Normalize(...)
```

adjusts pixel values to match what the pretrained model expects.

The complete flow becomes:

```text
User Image
    ↓
Resize
    ↓
CenterCrop
    ↓
ToTensor
    ↓
Normalize
    ↓
Model Prediction
```

---

# Comparing All Three Pipelines

At this point, our project contains three preprocessing pipelines.

## Training Pipeline

Goal:

```text
Improve generalization.
```

Uses:

```python
train_transforms
```

Includes:

* Augmentation
* Randomness
* Normalization

---

## Validation Pipeline

Goal:

```text
Evaluate performance consistently.
```

Uses:

```python
val_transforms
```

Includes:

* Deterministic preprocessing
* Normalization

---

## Inference Pipeline

Goal:

```text
Generate reliable predictions for new images.
```

Uses:

```python
inference_transforms
```

Includes:

* Deterministic preprocessing
* Same normalization as training

---

# Final Code for `transforms.py`

Your file should now look like this:

```python
from torchvision import transforms


train_transforms = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


val_transforms = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


inference_transforms = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])
```

---

# Key Interview Takeaway

A common interview question is:

> Why should inference preprocessing be similar to validation preprocessing rather than training preprocessing?

A good answer is:

> Training preprocessing often includes random augmentations to improve model generalization. Validation and inference aim to provide stable and reproducible inputs so that performance measurements and predictions remain consistent. Therefore, inference preprocessing should closely match validation preprocessing while preserving the same normalization used during training.
