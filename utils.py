
import torch
import numpy as np

from torchvision import transforms
from PIL import Image, ImageOps, ImageFilter
from scipy.ndimage import center_of_mass, shift


# ==============================
# Image Transformation
# ==============================

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])


# ==============================
# Image Preprocessing
# ==============================

def preprocess_image(image):

    if not isinstance(image, Image.Image):
        image = Image.open(image)

    # Convert to grayscale
    image = image.convert("L")

    # Improve contrast
    image = ImageOps.autocontrast(image)

    # Convert to black background
    if np.mean(np.array(image)) > 127:
        image = ImageOps.invert(image)

    # Remove background noise
    image = image.point(
        lambda p: 0 if p < 40 else p
    )

    # Crop the digit
    bbox = image.getbbox()

    if bbox is None:
        raise ValueError("No digit detected.")

    image = image.crop(bbox)

    # Resize while preserving aspect ratio
    scale = 20.0 / max(image.size)

    new_width = max(1, round(image.width * scale))
    new_height = max(1, round(image.height * scale))

    image = image.resize(
        (new_width, new_height),
        Image.Resampling.LANCZOS
    )

    # Create a 28 x 28 canvas
    canvas = Image.new("L", (28, 28), 0)

    canvas.paste(
        image,
        (
            (28 - new_width) // 2,
            (28 - new_height) // 2
        )
    )

    # Smooth the digit
    canvas = canvas.filter(
        ImageFilter.GaussianBlur(radius=0.4)
    )

    # Center of mass alignment
    arr = np.array(canvas, dtype=np.float32)

    if arr.sum() == 0:
        raise ValueError("No digit detected.")

    cy, cx = center_of_mass(arr)

    arr = shift(
        arr,
        shift=(13.5 - cy, 13.5 - cx),
        order=1,
        mode="constant",
        cval=0
    )

    arr = np.clip(arr, 0, 255).astype(np.uint8)

    canvas = Image.fromarray(arr)

    # Convert to normalized tensor
    image_tensor = transform(canvas).unsqueeze(0)

    return canvas, image_tensor


# ==============================
# Digit Prediction
# ==============================

def predict_digit(model, image_tensor):

    model.eval()

    device = next(model.parameters()).device

    image_tensor = image_tensor.to(device)

    with torch.inference_mode():

        outputs = model(image_tensor)

        probabilities = torch.softmax(
            outputs, dim=1
        )

        confidence, prediction = torch.max(
            probabilities, dim=1
        )

    return (
        prediction.item(),
        confidence.item(),
        probabilities.cpu().numpy()[0]
    )
