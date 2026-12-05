# ================================================================
# DEEPSHIELD V9
# CLEAN 44K MULTI-BRANCH IMAGE FORENSIC DETECTOR
#
# DATASET:
#   D:\DeepShield\datasets\v9_clean2
#
# SPLIT:
#   TRAIN = 30,000
#   VALID = 7,000
#   TEST  = 7,000
#
# ARCHITECTURE:
#   RGB + FFT + SRM + LOCAL FORENSICS
#   EfficientNet-B0 RGB backbone
#   Forensic CNN branches
#   Channel Gates
#   Multi-Head Attention
#   Branch Attention
#   Fusion Classifier
#
# LABELS:
#   0 = REAL
#   1 = FAKE
#
# BEST CHECKPOINT:
#   D:\DeepShield\weights\deepshield_image_v9.pth
# ================================================================

import os
import random
import math
import time
from pathlib import Path
from collections import Counter

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader

from torchvision import transforms
from torchvision.models import (
    efficientnet_b0,
    EfficientNet_B0_Weights
)

from PIL import Image


# ================================================================
# CONFIGURATION
# ================================================================

SEED = 42

IMAGE_SIZE = 224

BATCH_SIZE = 16

EPOCHS = 8

LEARNING_RATE = 1e-4

WEIGHT_DECAY = 1e-4

NUM_WORKERS = 0

PATIENCE = 3

DATASET_ROOT = Path(
    r"D:\DeepShield\datasets\v9_clean2"
)

MODEL_PATH = Path(
    r"D:\DeepShield\weights\deepshield_image_v9.pth"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ================================================================
# HEADER
# ================================================================

print()
print("=" * 75)
print("DEEPSHIELD V9")
print("CLEAN 44K MULTI-BRANCH IMAGE FORENSIC DETECTOR")
print("=" * 75)

print()
print("Device:", DEVICE)

if DEVICE.type == "cuda":

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )

else:

    cpu_count = os.cpu_count() or 2

    torch.set_num_threads(
        max(1, cpu_count - 1)
    )

    print(
        "CPU threads:",
        torch.get_num_threads()
    )


# ================================================================
# SEED
# ================================================================

random.seed(SEED)

np.random.seed(SEED)

torch.manual_seed(SEED)

if torch.cuda.is_available():

    torch.cuda.manual_seed_all(SEED)


# ================================================================
# CREATE WEIGHTS DIRECTORY
# ================================================================

MODEL_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)


# ================================================================
# DATASET CHECK
# ================================================================

if not DATASET_ROOT.exists():

    raise FileNotFoundError(
        f"\nDataset not found:\n{DATASET_ROOT}"
    )


required_folders = [

    DATASET_ROOT / "train" / "real",
    DATASET_ROOT / "train" / "fake",

    DATASET_ROOT / "valid" / "real",
    DATASET_ROOT / "valid" / "fake",

    DATASET_ROOT / "test" / "real",
    DATASET_ROOT / "test" / "fake",
]


for folder in required_folders:

    if not folder.exists():

        raise FileNotFoundError(
            f"\nRequired folder missing:\n{folder}"
        )


# ================================================================
# TRANSFORMS
# ================================================================

train_transform = transforms.Compose([

    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    transforms.RandomHorizontalFlip(
        p=0.5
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


val_transform = transforms.Compose([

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


# ================================================================
# DENORMALIZE RGB
# ================================================================

def denormalize_rgb(x):

    mean = torch.tensor(

        [
            0.485,
            0.456,
            0.406
        ],

        device=x.device,

        dtype=x.dtype

    ).view(
        1,
        3,
        1,
        1
    )

    std = torch.tensor(

        [
            0.229,
            0.224,
            0.225
        ],

        device=x.device,

        dtype=x.dtype

    ).view(
        1,
        3,
        1,
        1
    )

    return torch.clamp(
        x * std + mean,
        0.0,
        1.0
    )


# ================================================================
# RGB → GRAYSCALE
# ================================================================

def rgb_to_gray(rgb):

    return (

        0.299 * rgb[:, 0:1]

        +

        0.587 * rgb[:, 1:2]

        +

        0.114 * rgb[:, 2:3]

    )


# ================================================================
# FFT FORENSIC FEATURES
# ================================================================

def create_fft_features(rgb):

    gray = rgb_to_gray(
        rgb
    ).float()

    fft = torch.fft.fft2(
        gray,
        dim=(-2, -1)
    )

    fft = torch.fft.fftshift(
        fft,
        dim=(-2, -1)
    )

    magnitude = torch.log1p(
        torch.abs(fft)
    )

    _, _, h, w = magnitude.shape

    yy, xx = torch.meshgrid(

        torch.arange(
            h,
            device=rgb.device
        ),

        torch.arange(
            w,
            device=rgb.device
        ),

        indexing="ij"
    )

    cy = h // 2
    cx = w // 2

    distance = torch.sqrt(

        (yy.float() - cy) ** 2

        +

        (xx.float() - cx) ** 2
    )

    max_distance = math.sqrt(

        (h / 2) ** 2

        +

        (w / 2) ** 2
    )

    radius = (
        distance /
        max_distance
    )

    high_mask = (
        radius > 0.45
    ).float()

    mid_mask = (

        (radius > 0.20)

        &

        (radius <= 0.65)

    ).float()

    high = (
        magnitude *
        high_mask
    )

    mid = (
        magnitude *
        mid_mask
    )

    smooth = F.avg_pool2d(

        magnitude,

        kernel_size=9,

        stride=1,

        padding=4
    )

    residual = (
        magnitude -
        smooth
    )

    features = torch.cat(

        [
            high,
            mid,
            residual
        ],

        dim=1
    )

    mean = features.mean(

        dim=(2, 3),

        keepdim=True
    )

    std = (

        features.std(

            dim=(2, 3),

            keepdim=True

        )

        +

        1e-6

    )

    features = (

        features -
        mean

    ) / std

    return torch.nan_to_num(
        features
    )


# ================================================================
# SRM / HIGH-PASS FEATURES
# ================================================================

def create_srm_features(rgb):

    gray = rgb_to_gray(
        rgb
    )

    device = rgb.device

    dtype = rgb.dtype

    kernels = torch.tensor(

        [

            [

                [0, 0, 0],

                [0, -1, 1],

                [0, 0, 0]

            ],

            [

                [0, 0, 0],

                [0, -1, 0],

                [0, 1, 0]

            ],

            [

                [0, 0, 0],

                [1, -2, 1],

                [0, 0, 0]

            ]

        ],

        dtype=dtype,

        device=device

    ).unsqueeze(1)

    features = F.conv2d(

        gray,

        kernels,

        padding=1
    )

    features = torch.clamp(

        features,

        -3.0,

        3.0
    )

    mean = features.mean(

        dim=(2, 3),

        keepdim=True
    )

    std = (

        features.std(

            dim=(2, 3),

            keepdim=True

        )

        +

        1e-6

    )

    features = (

        features -
        mean

    ) / std

    return torch.nan_to_num(
        features
    )


# ================================================================
# LOCAL FORENSIC FEATURES
# ================================================================

def create_local_features(rgb):

    gray = rgb_to_gray(
        rgb
    )

    device = rgb.device

    dtype = rgb.dtype

    sobel_x = torch.tensor(

        [

            [-1, 0, 1],

            [-2, 0, 2],

            [-1, 0, 1]

        ],

        dtype=dtype,

        device=device

    ).view(
        1,
        1,
        3,
        3
    )

    sobel_y = torch.tensor(

        [

            [-1, -2, -1],

            [0, 0, 0],

            [1, 2, 1]

        ],

        dtype=dtype,

        device=device

    ).view(
        1,
        1,
        3,
        3
    )

    laplacian = torch.tensor(

        [

            [0, 1, 0],

            [1, -4, 1],

            [0, 1, 0]

        ],

        dtype=dtype,

        device=device

    ).view(
        1,
        1,
        3,
        3
    )

    gx = F.conv2d(

        gray,

        sobel_x,

        padding=1
    )

    gy = F.conv2d(

        gray,

        sobel_y,

        padding=1
    )

    edges = torch.sqrt(

        gx ** 2

        +

        gy ** 2

        +

        1e-6
    )

    lap = F.conv2d(

        gray,

        laplacian,

        padding=1
    )

    local = torch.cat(

        [
            gray,
            edges,
            lap
        ],

        dim=1
    )

    mean = local.mean(

        dim=(2, 3),

        keepdim=True
    )

    std = (

        local.std(

            dim=(2, 3),

            keepdim=True

        )

        +

        1e-6

    )

    local = (

        local -
        mean

    ) / std

    return torch.nan_to_num(
        local
    )


# ================================================================
# DATASET
# ================================================================

class DeepShieldDataset(Dataset):

    def __init__(
        self,
        root,
        split,
        transform
    ):

        self.root = Path(root)

        self.split = split

        self.transform = transform

        self.samples = []

        real_dir = (
            self.root /
            split /
            "real"
        )

        fake_dir = (
            self.root /
            split /
            "fake"
        )

        extensions = {

            ".jpg",
            ".jpeg",
            ".png",
            ".tif",
            ".tiff",
            ".bmp"

        }

        for path in sorted(
            real_dir.iterdir()
        ):

            if (

                path.is_file()

                and

                path.suffix.lower()
                in extensions

            ):

                self.samples.append(

                    (
                        path,
                        0
                    )

                )

        for path in sorted(
            fake_dir.iterdir()
        ):

            if (

                path.is_file()

                and

                path.suffix.lower()
                in extensions

            ):

                self.samples.append(

                    (
                        path,
                        1
                    )

                )

        if len(self.samples) == 0:

            raise RuntimeError(

                f"No images found in:\n"
                f"{self.root / split}"

            )

    def __len__(self):

        return len(
            self.samples
        )

    def __getitem__(
        self,
        index
    ):

        path, label = (
            self.samples[index]
        )

        try:

            image = Image.open(
                path
            ).convert(
                "RGB"
            )

        except Exception as e:

            raise RuntimeError(

                f"Could not read image:\n"
                f"{path}\n"
                f"{e}"

            )

        rgb = self.transform(
            image
        )

        # --------------------------------------------------------
        # Forensic features are generated from the original
        # normalized RGB image after denormalization.
        # --------------------------------------------------------

        raw_rgb = denormalize_rgb(

            rgb.unsqueeze(0)

        ).squeeze(0)

        frequency = create_fft_features(

            raw_rgb.unsqueeze(0)

        ).squeeze(0)

        srm = create_srm_features(

            raw_rgb.unsqueeze(0)

        ).squeeze(0)

        local = create_local_features(

            raw_rgb.unsqueeze(0)

        ).squeeze(0)

        return (

            rgb.float(),

            frequency.float(),

            srm.float(),

            local.float(),

            torch.tensor(
                label,
                dtype=torch.long
            )

        )


# ================================================================
# FORENSIC CNN
# ================================================================

class ForensicCNN(nn.Module):

    def __init__(
        self,
        in_channels,
        output_dim=128
    ):

        super().__init__()

        self.net = nn.Sequential(

            nn.Conv2d(

                in_channels,

                32,

                3,

                padding=1,

                bias=False

            ),

            nn.BatchNorm2d(32),

            nn.GELU(),

            nn.Conv2d(

                32,

                64,

                3,

                padding=1,

                bias=False

            ),

            nn.BatchNorm2d(64),

            nn.GELU(),

            nn.MaxPool2d(2),

            nn.Conv2d(

                64,

                96,

                3,

                padding=1,

                bias=False

            ),

            nn.BatchNorm2d(96),

            nn.GELU(),

            nn.MaxPool2d(2),

            nn.Conv2d(

                96,

                128,

                3,

                padding=1,

                bias=False

            ),

            nn.BatchNorm2d(128),

            nn.GELU(),

            nn.AdaptiveAvgPool2d(1)

        )

        self.projection = nn.Sequential(

            nn.Flatten(),

            nn.Linear(

                128,

                output_dim

            ),

            nn.LayerNorm(
                output_dim
            ),

            nn.GELU(),

            nn.Dropout(0.20)

        )

    def forward(self, x):

        x = self.net(x)

        return self.projection(x)


# ================================================================
# CHANNEL GATE
# ================================================================

class ChannelGate(nn.Module):

    def __init__(
        self,
        dim=128
    ):

        super().__init__()

        hidden = max(
            dim // 4,
            8
        )

        self.gate = nn.Sequential(

            nn.Linear(
                dim,
                hidden
            ),

            nn.GELU(),

            nn.Linear(
                hidden,
                dim
            ),

            nn.Sigmoid()

        )

    def forward(self, x):

        return (
            x *
            self.gate(x)
        )


# ================================================================
# DEEPSHIELD V9 MODEL
# ================================================================

class DeepShieldV9(nn.Module):

    def __init__(self):

        super().__init__()

        print()
        print(
            "Loading EfficientNet-B0..."
        )

        weights = (
            EfficientNet_B0_Weights.DEFAULT
        )

        backbone = efficientnet_b0(
            weights=weights
        )

        backbone.classifier = nn.Identity()

        self.rgb_backbone = backbone

        # --------------------------------------------------------
        # RGB branch
        # --------------------------------------------------------

        self.rgb_projection = nn.Sequential(

            nn.Linear(
                1280,
                256
            ),

            nn.LayerNorm(256),

            nn.GELU(),

            nn.Dropout(0.20),

            nn.Linear(
                256,
                128
            ),

            nn.LayerNorm(128),

            nn.GELU()

        )

        # --------------------------------------------------------
        # Forensic branches
        # --------------------------------------------------------

        self.fft_branch = ForensicCNN(
            3,
            128
        )

        self.srm_branch = ForensicCNN(
            3,
            128
        )

        self.local_branch = ForensicCNN(
            3,
            128
        )

        # --------------------------------------------------------
        # Channel gates
        # --------------------------------------------------------

        self.rgb_gate = ChannelGate(
            128
        )

        self.fft_gate = ChannelGate(
            128
        )

        self.srm_gate = ChannelGate(
            128
        )

        self.local_gate = ChannelGate(
            128
        )

        # --------------------------------------------------------
        # Cross-branch attention
        # --------------------------------------------------------

        self.attention = nn.MultiheadAttention(

            embed_dim=128,

            num_heads=4,

            dropout=0.10,

            batch_first=True

        )

        self.norm1 = nn.LayerNorm(
            128
        )

        # --------------------------------------------------------
        # FFN
        # --------------------------------------------------------

        self.ffn = nn.Sequential(

            nn.Linear(
                128,
                256
            ),

            nn.GELU(),

            nn.Dropout(0.15),

            nn.Linear(
                256,
                128
            )

        )

        self.norm2 = nn.LayerNorm(
            128
        )

        # --------------------------------------------------------
        # Branch importance score
        # --------------------------------------------------------

        self.branch_score = nn.Sequential(

            nn.Linear(
                128,
                32
            ),

            nn.GELU(),

            nn.Linear(
                32,
                1
            )

        )

        # --------------------------------------------------------
        # Final classifier
        # --------------------------------------------------------

        self.classifier = nn.Sequential(

            nn.Linear(
                128 * 4,
                512
            ),

            nn.LayerNorm(512),

            nn.GELU(),

            nn.Dropout(0.30),

            nn.Linear(
                512,
                256
            ),

            nn.LayerNorm(256),

            nn.GELU(),

            nn.Dropout(0.20),

            nn.Linear(
                256,
                2
            )

        )

    def forward(

        self,

        rgb,

        frequency,

        srm,

        local

    ):

        # --------------------------------------------------------
        # RGB
        # --------------------------------------------------------

        rgb_features = (
            self.rgb_backbone(rgb)
        )

        rgb_features = (
            self.rgb_projection(
                rgb_features
            )
        )

        # --------------------------------------------------------
        # FORENSIC
        # --------------------------------------------------------

        fft_features = (
            self.fft_branch(
                frequency
            )
        )

        srm_features = (
            self.srm_branch(
                srm
            )
        )

        local_features = (
            self.local_branch(
                local
            )
        )

        # --------------------------------------------------------
        # GATES
        # --------------------------------------------------------

        rgb_features = (
            self.rgb_gate(
                rgb_features
            )
        )

        fft_features = (
            self.fft_gate(
                fft_features
            )
        )

        srm_features = (
            self.srm_gate(
                srm_features
            )
        )

        local_features = (
            self.local_gate(
                local_features
            )
        )

        # --------------------------------------------------------
        # CREATE FOUR TOKENS
        # --------------------------------------------------------

        tokens = torch.stack(

            [

                rgb_features,

                fft_features,

                srm_features,

                local_features

            ],

            dim=1

        )

        # --------------------------------------------------------
        # MULTI-HEAD ATTENTION
        # --------------------------------------------------------

        attended, _ = self.attention(

            tokens,

            tokens,

            tokens,

            need_weights=False

        )

        tokens = self.norm1(

            tokens +
            attended

        )

        # --------------------------------------------------------
        # FEED FORWARD
        # --------------------------------------------------------

        tokens = self.norm2(

            tokens +

            self.ffn(
                tokens
            )

        )

        # --------------------------------------------------------
        # LEARNED BRANCH WEIGHTS
        # --------------------------------------------------------

        scores = self.branch_score(
            tokens
        )

        weights = torch.softmax(

            scores,

            dim=1

        )

        tokens = (
            tokens *
            weights
        )

        # --------------------------------------------------------
        # FUSION
        # --------------------------------------------------------

        fused = tokens.reshape(

            tokens.size(0),

            -1

        )

        # --------------------------------------------------------
        # CLASSIFIER
        # --------------------------------------------------------

        return self.classifier(
            fused
        )


# ================================================================
# METRICS
# ================================================================

def calculate_metrics(
    predictions,
    labels
):

    predictions = np.asarray(
        predictions
    )

    labels = np.asarray(
        labels
    )

    tp = np.sum(

        (predictions == 1)

        &

        (labels == 1)

    )

    tn = np.sum(

        (predictions == 0)

        &

        (labels == 0)

    )

    fp = np.sum(

        (predictions == 1)

        &

        (labels == 0)

    )

    fn = np.sum(

        (predictions == 0)

        &

        (labels == 1)

    )

    accuracy = (

        (tp + tn)

        /

        max(
            tp + tn + fp + fn,
            1
        )

    )

    precision = (

        tp

        /

        max(
            tp + fp,
            1
        )

    )

    recall = (

        tp

        /

        max(
            tp + fn,
            1
        )

    )

    f1 = (

        2 *
        precision *
        recall

        /

        max(
            precision + recall,
            1e-8
        )

    )

    return {

        "accuracy":
            accuracy * 100,

        "precision":
            precision * 100,

        "recall":
            recall * 100,

        "f1":
            f1 * 100,

        "tp":
            int(tp),

        "tn":
            int(tn),

        "fp":
            int(fp),

        "fn":
            int(fn)

    }


# ================================================================
# LOAD DATASETS
# ================================================================

print()
print("=" * 75)
print("LOADING V9 DATASETS")
print("=" * 75)

print()
print(
    "Dataset:",
    DATASET_ROOT
)

train_dataset = DeepShieldDataset(

    DATASET_ROOT,

    "train",

    train_transform

)

valid_dataset = DeepShieldDataset(

    DATASET_ROOT,

    "valid",

    val_transform

)

test_dataset = DeepShieldDataset(

    DATASET_ROOT,

    "test",

    val_transform

)


# ================================================================
# DATASET COUNTS
# ================================================================

train_counts = Counter(

    label

    for _, label

    in train_dataset.samples

)

valid_counts = Counter(

    label

    for _, label

    in valid_dataset.samples

)

test_counts = Counter(

    label

    for _, label

    in test_dataset.samples

)


print()
print("TRAIN")
print(
    "REAL:",
    train_counts[0]
)

print(
    "FAKE:",
    train_counts[1]
)

print(
    "TOTAL:",
    len(train_dataset)
)


print()
print("VALIDATION")

print(
    "REAL:",
    valid_counts[0]
)

print(
    "FAKE:",
    valid_counts[1]
)

print(
    "TOTAL:",
    len(valid_dataset)
)


print()
print("TEST")

print(
    "REAL:",
    test_counts[0]
)

print(
    "FAKE:",
    test_counts[1]
)

print(
    "TOTAL:",
    len(test_dataset)
)


# ================================================================
# DATA LOADERS
# ================================================================

train_loader = DataLoader(

    train_dataset,

    batch_size=BATCH_SIZE,

    shuffle=True,

    num_workers=NUM_WORKERS,

    pin_memory=(
        DEVICE.type == "cuda"
    )

)

valid_loader = DataLoader(

    valid_dataset,

    batch_size=BATCH_SIZE,

    shuffle=False,

    num_workers=NUM_WORKERS,

    pin_memory=(
        DEVICE.type == "cuda"
    )

)

test_loader = DataLoader(

    test_dataset,

    batch_size=BATCH_SIZE,

    shuffle=False,

    num_workers=NUM_WORKERS,

    pin_memory=(
        DEVICE.type == "cuda"
    )

)


print()
print(
    "Train batches:",
    len(train_loader)
)

print(
    "Validation batches:",
    len(valid_loader)
)

print(
    "Test batches:",
    len(test_loader)
)


# ================================================================
# MODEL
# ================================================================

print()
print("=" * 75)
print("BUILDING DEEPSHIELD V9")
print("=" * 75)

model = DeepShieldV9()

model = model.to(
    DEVICE
)


# ================================================================
# PARAMETER COUNT
# ================================================================

total_parameters = sum(

    p.numel()

    for p in model.parameters()

)

trainable_parameters = sum(

    p.numel()

    for p in model.parameters()

    if p.requires_grad

)


print()
print(
    "Total parameters:",
    f"{total_parameters:,}"
)

print(
    "Trainable parameters:",
    f"{trainable_parameters:,}"
)


# ================================================================
# ARCHITECTURE TEST
# ================================================================

print()
print("=" * 75)
print("V9 ARCHITECTURE TEST")
print("=" * 75)


model.train()


test_batch = next(
    iter(train_loader)
)


test_rgb = test_batch[0].to(
    DEVICE
)

test_fft = test_batch[1].to(
    DEVICE
)

test_srm = test_batch[2].to(
    DEVICE
)

test_local = test_batch[3].to(
    DEVICE
)

test_labels = test_batch[4].to(
    DEVICE
)


print()
print(
    "RGB:",
    tuple(test_rgb.shape)
)

print(
    "FFT:",
    tuple(test_fft.shape)
)

print(
    "SRM:",
    tuple(test_srm.shape)
)

print(
    "Local:",
    tuple(test_local.shape)
)

print(
    "Labels:",
    tuple(test_labels.shape)
)


test_output = model(

    test_rgb,

    test_fft,

    test_srm,

    test_local

)


print(
    "Output:",
    tuple(test_output.shape)
)


test_arch_loss = nn.CrossEntropyLoss()(

    test_output,

    test_labels

)


print(
    "Test loss:",
    f"{test_arch_loss.item():.4f}"
)


test_arch_loss.backward()


model.zero_grad(
    set_to_none=True
)


print()
print("Forward: OK")
print("Backward: OK")
print("V9 architecture test: PASSED")


# ================================================================
# CLASS WEIGHTS
# ================================================================

total_train = (

    train_counts[0]

    +

    train_counts[1]

)

weight_real = (

    total_train

    /

    (

        2 *

        max(
            train_counts[0],
            1
        )

    )

)

weight_fake = (

    total_train

    /

    (

        2 *

        max(
            train_counts[1],
            1
        )

    )

)


class_weights = torch.tensor(

    [

        weight_real,

        weight_fake

    ],

    dtype=torch.float32,

    device=DEVICE

)


print()
print("Class weights:")

print(
    "REAL:",
    f"{weight_real:.4f}"
)

print(
    "FAKE:",
    f"{weight_fake:.4f}"
)


# ================================================================
# LOSS
# ================================================================

criterion = nn.CrossEntropyLoss(

    weight=class_weights,

    label_smoothing=0.02

)


# ================================================================
# OPTIMIZER
# ================================================================

optimizer = torch.optim.AdamW(

    model.parameters(),

    lr=LEARNING_RATE,

    weight_decay=WEIGHT_DECAY

)


# ================================================================
# SCHEDULER
# ================================================================

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(

    optimizer,

    T_max=EPOCHS

)


# ================================================================
# AMP
# ================================================================

use_amp = (
    DEVICE.type == "cuda"
)


if use_amp:

    scaler = torch.amp.GradScaler(
        "cuda"
    )

else:

    scaler = None


# ================================================================
# TRAINING STATE
# ================================================================

best_val_f1 = 0.0

best_val_accuracy = 0.0

best_epoch = 0

epochs_without_improvement = 0


# ================================================================
# TRAINING LOOP
# ================================================================

print()
print("=" * 75)
print("STARTING DEEPSHIELD V9 TRAINING")
print("=" * 75)


for epoch in range(EPOCHS):

    epoch_start = time.time()


    print()
    print("=" * 75)

    print(
        f"EPOCH {epoch + 1}/{EPOCHS}"
    )

    print("=" * 75)


    # ============================================================
    # TRAIN
    # ============================================================

    model.train()


    running_loss = 0.0

    train_predictions = []

    train_labels = []


    for batch_index, batch in enumerate(

        train_loader,

        start=1

    ):

        rgb = batch[0].to(
            DEVICE
        )

        frequency = batch[1].to(
            DEVICE
        )

        srm = batch[2].to(
            DEVICE
        )

        local = batch[3].to(
            DEVICE
        )

        labels = batch[4].to(
            DEVICE
        )


        optimizer.zero_grad(
            set_to_none=True
        )


        if use_amp:

            with torch.autocast(

                device_type="cuda",

                dtype=torch.float16

            ):

                outputs = model(

                    rgb,

                    frequency,

                    srm,

                    local

                )

                loss = criterion(

                    outputs,

                    labels

                )


            scaler.scale(
                loss
            ).backward()


            scaler.unscale_(
                optimizer
            )


            torch.nn.utils.clip_grad_norm_(

                model.parameters(),

                2.0

            )


            scaler.step(
                optimizer
            )

            scaler.update()


        else:

            outputs = model(

                rgb,

                frequency,

                srm,

                local

            )

            loss = criterion(

                outputs,

                labels

            )


            loss.backward()


            torch.nn.utils.clip_grad_norm_(

                model.parameters(),

                2.0

            )


            optimizer.step()


        running_loss += (

            loss.item()

            *

            labels.size(0)

        )


        predictions = torch.argmax(

            outputs,

            dim=1

        )


        train_predictions.extend(

            predictions.detach()

            .cpu()

            .numpy()

            .tolist()

        )


        train_labels.extend(

            labels.detach()

            .cpu()

            .numpy()

            .tolist()

        )


        if (

            batch_index == 1

            or

            batch_index % 100 == 0

            or

            batch_index == len(train_loader)

        ):

            current_accuracy = (

                np.mean(

                    np.asarray(
                        train_predictions
                    )

                    ==

                    np.asarray(
                        train_labels
                    )

                )

                *

                100

            )


            print(

                f"Batch "
                f"{batch_index}/"
                f"{len(train_loader)} "

                f"| Loss "
                f"{loss.item():.4f} "

                f"| Acc "
                f"{current_accuracy:.2f}%"

            )


    # ============================================================
    # TRAIN METRICS
    # ============================================================

    train_loss = (

        running_loss

        /

        len(train_dataset)

    )


    train_metrics = calculate_metrics(

        train_predictions,

        train_labels

    )


    # ============================================================
    # VALIDATION
    # ============================================================

    model.eval()


    valid_loss_total = 0.0

    valid_predictions = []

    valid_labels = []


    with torch.no_grad():

        for batch in valid_loader:

            rgb = batch[0].to(
                DEVICE
            )

            frequency = batch[1].to(
                DEVICE
            )

            srm = batch[2].to(
                DEVICE
            )

            local = batch[3].to(
                DEVICE
            )

            labels = batch[4].to(
                DEVICE
            )


            if use_amp:

                with torch.autocast(

                    device_type="cuda",

                    dtype=torch.float16

                ):

                    outputs = model(

                        rgb,

                        frequency,

                        srm,

                        local

                    )

                    loss = criterion(

                        outputs,

                        labels

                    )

            else:

                outputs = model(

                    rgb,

                    frequency,

                    srm,

                    local

                )

                loss = criterion(

                    outputs,

                    labels

                )


            valid_loss_total += (

                loss.item()

                *

                labels.size(0)

            )


            predictions = torch.argmax(

                outputs,

                dim=1

            )


            valid_predictions.extend(

                predictions.cpu()

                .numpy()

                .tolist()

            )


            valid_labels.extend(

                labels.cpu()

                .numpy()

                .tolist()

            )


    valid_loss = (

        valid_loss_total

        /

        len(valid_dataset)

    )


    valid_metrics = calculate_metrics(

        valid_predictions,

        valid_labels

    )


    # ============================================================
    # SCHEDULER
    # ============================================================

    scheduler.step()


    current_lr = (

        optimizer.param_groups[0]["lr"]

    )


    # ============================================================
    # TIME
    # ============================================================

    epoch_time = (

        time.time()

        -

        epoch_start

    )


    # ============================================================
    # PRINT RESULTS
    # ============================================================

    print()
    print("-" * 75)

    print(
        f"Train Loss: "
        f"{train_loss:.4f}"
    )

    print(
        f"Train Accuracy: "
        f"{train_metrics['accuracy']:.2f}%"
    )

    print(
        f"Train Precision: "
        f"{train_metrics['precision']:.2f}%"
    )

    print(
        f"Train Recall: "
        f"{train_metrics['recall']:.2f}%"
    )

    print(
        f"Train F1: "
        f"{train_metrics['f1']:.2f}%"
    )

    print()

    print(
        f"Validation Loss: "
        f"{valid_loss:.4f}"
    )

    print(
        f"Validation Accuracy: "
        f"{valid_metrics['accuracy']:.2f}%"
    )

    print(
        f"Validation Precision: "
        f"{valid_metrics['precision']:.2f}%"
    )

    print(
        f"Validation Recall: "
        f"{valid_metrics['recall']:.2f}%"
    )

    print(
        f"Validation F1: "
        f"{valid_metrics['f1']:.2f}%"
    )

    print()

    print("VALIDATION CONFUSION MATRIX")

    print(
        "REAL correctly detected:",
        valid_metrics["tn"]
    )

    print(
        "REAL classified FAKE:",
        valid_metrics["fp"]
    )

    print(
        "FAKE correctly detected:",
        valid_metrics["tp"]
    )

    print(
        "FAKE classified REAL:",
        valid_metrics["fn"]
    )

    print()

    print(
        "Learning rate:",
        f"{current_lr:.8f}"
    )

    print(
        "Epoch time:",
        f"{epoch_time / 60:.2f} minutes"
    )

    print("-" * 75)


    # ============================================================
    # SAVE BEST
    # ============================================================

    if (

        valid_metrics["f1"]

        >

        best_val_f1

    ):

        best_val_f1 = (
            valid_metrics["f1"]
        )

        best_val_accuracy = (
            valid_metrics["accuracy"]
        )

        best_epoch = (
            epoch + 1
        )

        epochs_without_improvement = 0


        checkpoint = {

            "model_state_dict":
                model.state_dict(),

            "optimizer_state_dict":
                optimizer.state_dict(),

            "scheduler_state_dict":
                scheduler.state_dict(),

            "best_val_f1":
                best_val_f1,

            "best_val_accuracy":
                best_val_accuracy,

            "best_epoch":
                best_epoch,

            "architecture":
                "DeepShield V9",

            "classes":
                [
                    "REAL",
                    "FAKE"
                ],

            "image_size":
                IMAGE_SIZE,

            "dataset_root":
                str(DATASET_ROOT),

            "train_size":
                len(train_dataset),

            "valid_size":
                len(valid_dataset),

            "test_size":
                len(test_dataset),

            "seed":
                SEED

        }


        torch.save(

            checkpoint,

            MODEL_PATH

        )


        print()
        print(
            "*** NEW BEST V9 MODEL ***"
        )

        print(
            "Saved:",
            MODEL_PATH
        )

        print(
            "Validation Accuracy:",
            f"{best_val_accuracy:.2f}%"
        )

        print(
            "Validation F1:",
            f"{best_val_f1:.2f}%"
        )


    else:

        epochs_without_improvement += 1


        print()
        print(
            "Validation F1 did not improve."
        )

        print(

            f"Patience: "
            f"{epochs_without_improvement}/"
            f"{PATIENCE}"

        )


        if (

            epochs_without_improvement

            >=

            PATIENCE

        ):

            print()
            print(
                "EARLY STOPPING"
            )

            break


# ================================================================
# LOAD BEST MODEL
# ================================================================

print()
print("=" * 75)
print("LOADING BEST V9 CHECKPOINT")
print("=" * 75)


if not MODEL_PATH.exists():

    raise RuntimeError(

        "Best model checkpoint was not created."

    )


checkpoint = torch.load(

    MODEL_PATH,

    map_location=DEVICE,

    weights_only=False

)


model.load_state_dict(

    checkpoint[
        "model_state_dict"
    ]

)

model.eval()


# ================================================================
# FINAL TEST
# ================================================================

print()
print("=" * 75)
print("FINAL V9 TEST EVALUATION")
print("=" * 75)


test_predictions = []

test_labels = []

test_loss_total = 0.0


with torch.no_grad():

    for batch in test_loader:

        rgb = batch[0].to(
            DEVICE
        )

        frequency = batch[1].to(
            DEVICE
        )

        srm = batch[2].to(
            DEVICE
        )

        local = batch[3].to(
            DEVICE
        )

        labels = batch[4].to(
            DEVICE
        )


        if use_amp:

            with torch.autocast(

                device_type="cuda",

                dtype=torch.float16

            ):

                outputs = model(

                    rgb,

                    frequency,

                    srm,

                    local

                )

                loss = criterion(

                    outputs,

                    labels

                )

        else:

            outputs = model(

                rgb,

                frequency,

                srm,

                local

            )

            loss = criterion(

                outputs,

                labels

            )


        test_loss_total += (

            loss.item()

            *

            labels.size(0)

        )


        predictions = torch.argmax(

            outputs,

            dim=1

        )


        test_predictions.extend(

            predictions.cpu()

            .numpy()

            .tolist()

        )


        test_labels.extend(

            labels.cpu()

            .numpy()

            .tolist()

        )


test_loss = (

    test_loss_total

    /

    len(test_dataset)

)


test_metrics = calculate_metrics(

    test_predictions,

    test_labels

)


# ================================================================
# FINAL RESULTS
# ================================================================

print()
print("=" * 75)
print("DEEPSHIELD V9 FINAL RESULTS")
print("=" * 75)

print()

print(
    "Best Validation Epoch:",
    best_epoch
)

print(
    "Best Validation Accuracy:",
    f"{best_val_accuracy:.2f}%"
)

print(
    "Best Validation F1:",
    f"{best_val_f1:.2f}%"
)

print()

print(
    "TEST LOSS:",
    f"{test_loss:.4f}"
)

print(
    "TEST ACCURACY:",
    f"{test_metrics['accuracy']:.2f}%"
)

print(
    "TEST PRECISION:",
    f"{test_metrics['precision']:.2f}%"
)

print(
    "TEST RECALL:",
    f"{test_metrics['recall']:.2f}%"
)

print(
    "TEST F1:",
    f"{test_metrics['f1']:.2f}%"
)

print()

print("TEST CONFUSION MATRIX")

print(
    "REAL correctly detected:",
    test_metrics["tn"]
)

print(
    "REAL classified FAKE:",
    test_metrics["fp"]
)

print(
    "FAKE correctly detected:",
    test_metrics["tp"]
)

print(
    "FAKE classified REAL:",
    test_metrics["fn"]
)

print()

print(
    "Model:",
    MODEL_PATH
)

print(
    "Dataset:",
    DATASET_ROOT
)

print()

print("=" * 75)
print("DEEPSHIELD V9 TRAINING COMPLETE")
print("=" * 75)