import ast
import inspect
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision import transforms
from torchvision.models import (
    efficientnet_b0,
    EfficientNet_B0_Weights
)


# ============================================================
# DEEPSHIELD V9 EXACT IMAGE TESTER
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TRAINING_FILE = (
    PROJECT_ROOT /
    "training" /
    "train_image_v9.py"
)

MODEL_PATH = (
    PROJECT_ROOT /
    "weights" /
    "deepshield_image_v9.pth"
)

IMAGE_SIZE = 224

DEVICE = torch.device("cpu")

REAL = 0
FAKE = 1


# ============================================================
# CHECK FILES
# ============================================================

if not TRAINING_FILE.exists():
    raise FileNotFoundError(
        f"\nV9 training file not found:\n{TRAINING_FILE}"
    )

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"\nV9 model not found:\n{MODEL_PATH}"
    )


# ============================================================
# HEADER
# ============================================================

print()
print("=" * 75)
print("DEEPSHIELD V9 EXACT IMAGE TESTER")
print("=" * 75)

print()
print("Training source:")
print(TRAINING_FILE)

print()
print("Model:")
print(MODEL_PATH)

print()
print("Loading exact V9 architecture...")


# ============================================================
# READ TRAINING FILE
# ============================================================

source = TRAINING_FILE.read_text(
    encoding="utf-8"
)

tree = ast.parse(source)


# ============================================================
# NAMESPACE
# ============================================================

namespace = {
    "math": math,
    "np": np,
    "numpy": np,
    "torch": torch,
    "nn": nn,
    "F": F,
    "transforms": transforms,
    "efficientnet_b0": efficientnet_b0,
    "EfficientNet_B0_Weights":
        EfficientNet_B0_Weights,
}


# ============================================================
# FIND V9 CLASSES / FUNCTIONS
# ============================================================

wanted_classes = {}
wanted_functions = {}


for node in tree.body:

    if isinstance(node, ast.ClassDef):

        if node.name in (
            "ForensicCNN",
            "ChannelGate"
        ):

            wanted_classes[node.name] = node

        elif node.name.startswith("DeepShieldV9"):

            wanted_classes[node.name] = node

    elif isinstance(node, ast.FunctionDef):

        if node.name in (
            "denormalize_rgb",
            "rgb_to_gray",
            "create_fft_features",
            "create_srm_features",
            "create_local_features",
            "create_local_forensic_features",
            "create_frequency_features",
        ):

            wanted_functions[node.name] = node


# ============================================================
# CHECK REQUIRED CLASSES
# ============================================================

if "ForensicCNN" not in wanted_classes:

    raise RuntimeError(
        "\nCould not find ForensicCNN in:\n"
        f"{TRAINING_FILE}"
    )


if "ChannelGate" not in wanted_classes:

    raise RuntimeError(
        "\nCould not find ChannelGate in:\n"
        f"{TRAINING_FILE}"
    )


v9_model_names = [
    name
    for name in wanted_classes
    if name.startswith("DeepShieldV9")
]


if not v9_model_names:

    raise RuntimeError(
        "\nCould not find DeepShieldV9 in:\n"
        f"{TRAINING_FILE}"
    )


V9_MODEL_CLASS_NAME = v9_model_names[0]


# ============================================================
# EXECUTE EXACT FORENSIC FUNCTIONS
# ============================================================

for name, node in wanted_functions.items():

    code = compile(
        ast.Module(
            body=[node],
            type_ignores=[]
        ),
        filename=str(TRAINING_FILE),
        mode="exec"
    )

    exec(
        code,
        namespace
    )


# ============================================================
# EXECUTE EXACT MODEL CLASSES
# ============================================================

class_order = [
    "ForensicCNN",
    "ChannelGate",
    V9_MODEL_CLASS_NAME
]


for name in class_order:

    node = wanted_classes[name]

    code = compile(
        ast.Module(
            body=[node],
            type_ignores=[]
        ),
        filename=str(TRAINING_FILE),
        mode="exec"
    )

    exec(
        code,
        namespace
    )


# ============================================================
# GET EXACT MODEL
# ============================================================

V9Model = namespace[
    V9_MODEL_CLASS_NAME
]


print()
print(
    "Exact model class:",
    V9_MODEL_CLASS_NAME
)


# ============================================================
# CREATE MODEL
# ============================================================

model = V9Model()

model.to(DEVICE)

model.eval()


# ============================================================
# LOAD CHECKPOINT
# ============================================================

print()
print("Loading checkpoint...")


checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=False
)


# ============================================================
# EXTRACT STATE DICT
# ============================================================

if isinstance(checkpoint, dict):

    if "model_state_dict" in checkpoint:

        state_dict = checkpoint[
            "model_state_dict"
        ]

    elif "state_dict" in checkpoint:

        state_dict = checkpoint[
            "state_dict"
        ]

    else:

        state_dict = checkpoint

else:

    state_dict = checkpoint


# ============================================================
# REMOVE DATAPARALLEL PREFIX
# ============================================================

clean_state_dict = {}

for key, value in state_dict.items():

    if key.startswith("module."):

        key = key[7:]

    clean_state_dict[key] = value


# ============================================================
# STRICT CHECKPOINT LOADING
# ============================================================

print()
print("Checking checkpoint compatibility...")


try:

    model.load_state_dict(
        clean_state_dict,
        strict=True
    )

except RuntimeError as e:

    print()
    print("=" * 75)
    print("CHECKPOINT COMPATIBILITY FAILED")
    print("=" * 75)
    print()
    print(e)
    print()

    raise


print()
print("=" * 75)
print("CHECKPOINT COMPATIBILITY: PERFECT")
print("=" * 75)


# ============================================================
# IMAGE TRANSFORM
# ============================================================

transform = transforms.Compose([

    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    transforms.ToTensor(),

    transforms.Normalize(

        mean=[
            0.485,
            0.456,
            0.406
        ],

        std=[
            0.229,
            0.224,
            0.225
        ]
    )
])


# ============================================================
# IMAGE LOADER
# ============================================================

def prepare_image(image_path):

    image_path = Path(
        image_path
    )

    if not image_path.exists():

        raise FileNotFoundError(
            f"\nImage not found:\n{image_path}"
        )

    try:

        image = Image.open(
            image_path
        ).convert("RGB")

    except Exception as e:

        raise RuntimeError(
            f"\nCould not open image:\n"
            f"{image_path}\n\n"
            f"Error: {e}"
        )

    original_size = image.size

    rgb = transform(
        image
    ).unsqueeze(0)

    return (
        image,
        rgb,
        original_size
    )


# ============================================================
# EXACT V9 FORENSIC FEATURES
# ============================================================

def make_features(rgb):

    # --------------------------------------------------------
    # DENORMALIZE
    # --------------------------------------------------------

    denormalize_function = namespace.get(
        "denormalize_rgb"
    )

    if denormalize_function is None:

        raise RuntimeError(
            "\nCould not find "
            "denormalize_rgb() "
            "inside train_image_v9.py."
        )

    raw_rgb = denormalize_function(
        rgb
    )

    # --------------------------------------------------------
    # FFT
    # --------------------------------------------------------

    fft_function = namespace.get(
        "create_fft_features"
    )

    if fft_function is None:

        fft_function = namespace.get(
            "create_frequency_features"
        )

    if fft_function is None:

        raise RuntimeError(
            "\nCould not find the V9 "
            "FFT/frequency feature function "
            "inside train_image_v9.py."
        )

    frequency = fft_function(
        raw_rgb
    )

    # --------------------------------------------------------
    # SRM
    # --------------------------------------------------------

    srm_function = namespace.get(
        "create_srm_features"
    )

    if srm_function is None:

        raise RuntimeError(
            "\nCould not find "
            "create_srm_features() "
            "inside train_image_v9.py."
        )

    srm = srm_function(
        raw_rgb
    )

    # --------------------------------------------------------
    # LOCAL
    # --------------------------------------------------------

    local_function = namespace.get(
        "create_local_features"
    )

    if local_function is None:

        local_function = namespace.get(
            "create_local_forensic_features"
        )

    if local_function is None:

        raise RuntimeError(
            "\nCould not find the V9 "
            "local forensic feature function "
            "inside train_image_v9.py."
        )

    local = local_function(
        raw_rgb
    )

    return (
        rgb.float(),
        frequency.float(),
        srm.float(),
        local.float()
    )


# ============================================================
# PREDICTION
# ============================================================

@torch.no_grad()
def predict(image_path):

    image, rgb, original_size = (
        prepare_image(
            image_path
        )
    )

    (
        rgb,
        frequency,
        srm,
        local
    ) = make_features(
        rgb
    )

    rgb = rgb.to(DEVICE)
    frequency = frequency.to(DEVICE)
    srm = srm.to(DEVICE)
    local = local.to(DEVICE)

    # --------------------------------------------------------
    # CHECK EXACT FORWARD SIGNATURE
    # --------------------------------------------------------

    signature = inspect.signature(
        model.forward
    )

    parameters = [
        p
        for p in signature.parameters.values()
        if p.name != "self"
    ]

    if len(parameters) != 4:

        raise RuntimeError(
            "\nUnexpected V9 forward signature:\n"
            + str(signature)
            + "\n\n"
            "The tester stopped safely."
        )

    # --------------------------------------------------------
    # EXACT V9 FORWARD
    # --------------------------------------------------------

    outputs = model(
        rgb,
        frequency,
        srm,
        local
    )

    # --------------------------------------------------------
    # GET LOGITS
    # --------------------------------------------------------

    if isinstance(
        outputs,
        dict
    ):

        if "logits" not in outputs:

            raise RuntimeError(
                "\nV9 model returned a dictionary "
                "without 'logits'."
            )

        logits = outputs[
            "logits"
        ]

    else:

        logits = outputs

    # --------------------------------------------------------
    # SOFTMAX
    # --------------------------------------------------------

    probabilities = torch.softmax(
        logits,
        dim=1
    )[0]

    real_probability = (
        probabilities[REAL].item()
    )

    fake_probability = (
        probabilities[FAKE].item()
    )

    # --------------------------------------------------------
    # PREDICTION
    # --------------------------------------------------------

    if (
        fake_probability
        >=
        real_probability
    ):

        prediction = "FAKE"

    else:

        prediction = "REAL"

    confidence = max(
        real_probability,
        fake_probability
    )

    authenticity = (
        real_probability * 100.0
    )

    return {
        "path":
            str(image_path),

        "size":
            original_size,

        "prediction":
            prediction,

        "real_probability":
            real_probability,

        "fake_probability":
            fake_probability,

        "confidence":
            confidence,

        "authenticity":
            authenticity
    }


# ============================================================
# PRINT RESULT
# ============================================================

def print_result(result):

    print()
    print("=" * 75)
    print("DEEPSHIELD V9 ANALYSIS RESULT")
    print("=" * 75)

    print()

    print(
        "Image:",
        result["path"]
    )

    print(
        "Original size:",
        result["size"][0],
        "x",
        result["size"][1]
    )

    print()

    print(
        "PREDICTION :",
        result["prediction"]
    )

    print()

    print(
        f"REAL probability : "
        f"{result['real_probability'] * 100:.2f}%"
    )

    print(
        f"FAKE probability : "
        f"{result['fake_probability'] * 100:.2f}%"
    )

    print(
        f"Confidence       : "
        f"{result['confidence'] * 100:.2f}%"
    )

    print(
        f"Authenticity     : "
        f"{result['authenticity']:.2f}%"
    )

    print()

    print("=" * 75)


# ============================================================
# GET IMAGE PATH
# ============================================================

def get_image_path():

    # --------------------------------------------------------
    # COMMAND-LINE PATH
    # --------------------------------------------------------

    if len(sys.argv) > 1:

        image_path = " ".join(
            sys.argv[1:]
        ).strip()

        # ----------------------------------------------------
        # Remove accidental PowerShell &
        # ----------------------------------------------------

        if image_path.startswith("&"):

            image_path = (
                image_path[1:]
                .strip()
            )

        # ----------------------------------------------------
        # Remove surrounding quotes
        # ----------------------------------------------------

        if (
            len(image_path) >= 2
            and image_path[0] in (
                "'",
                '"'
            )
            and image_path[-1] ==
            image_path[0]
        ):

            image_path = image_path[
                1:-1
            ]

        return image_path

    # --------------------------------------------------------
    # INTERACTIVE MODE
    # --------------------------------------------------------

    print()
    print(
        "No image path was supplied."
    )

    print()
    print(
        "Enter ONLY the image path."
    )

    print(
        "Example:"
    )

    print(
        r"C:\Users\mihir\Desktop\photo.jpg"
    )

    print()

    return input(
        "Image path: "
    ).strip().strip(
        '"'
    ).strip("'")


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("V9 is ready.")

    image_path = get_image_path()

    if not image_path:

        raise RuntimeError(
            "\nNo image path supplied."
        )

    print()

    print(
        "Analyzing:"
    )

    print(
        image_path
    )

    print()

    try:

        result = predict(
            image_path
        )

        print_result(
            result
        )

    except KeyboardInterrupt:

        print()
        print(
            "Analysis cancelled."
        )

    except Exception as e:

        print()
        print("=" * 75)
        print("ANALYSIS ERROR")
        print("=" * 75)
        print()
        print(str(e))
        print()

        raise


# ============================================================
# START
# ============================================================

if __name__ == "__main__":

    main()