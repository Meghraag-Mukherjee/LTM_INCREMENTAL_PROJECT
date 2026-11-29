import json
import os

import pandas as pd
import torch

from PIL import Image, ImageOps

from transformers import (
    CLIPModel,
    CLIPProcessor
)


# ============================================================
# 1. SETTINGS
# ============================================================

CATALOG_PATH = (
    "data/catalog/products.csv"
)

EMBEDDING_PATH = (
    "models/clip_catalog_embeddings.pt"
)

METADATA_PATH = (
    "models/clip_catalog_metadata.json"
)

CLIP_MODEL_NAME = (
    "openai/clip-vit-base-patch32"
)


# ============================================================
# 2. CHECK DATA
# ============================================================

if not os.path.exists(
    CATALOG_PATH
):
    raise FileNotFoundError(
        f"Catalog metadata not found: "
        f"{CATALOG_PATH}"
    )


os.makedirs(
    "models",
    exist_ok=True
)


catalog_df = pd.read_csv(
    CATALOG_PATH
)


required_columns = {
    "product_id",
    "name",
    "description",
    "image_path"
}


missing_columns = (
    required_columns
    - set(catalog_df.columns)
)


if missing_columns:
    raise ValueError(
        "products.csv is missing columns: "
        f"{missing_columns}"
    )


catalog_df = catalog_df.dropna(
    subset=list(
        required_columns
    )
).reset_index(drop=True)


# ============================================================
# 3. LOAD CLIP
# ============================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


processor = (
    CLIPProcessor.from_pretrained(
        CLIP_MODEL_NAME
    )
)


model = CLIPModel.from_pretrained(
    CLIP_MODEL_NAME
)


model.to(device)

model.eval()


print("=" * 70)
print("BUILDING CLIP CATALOG INDEX")
print("=" * 70)

print(
    "Products:",
    len(catalog_df)
)

print(
    "Device:",
    device
)


# ============================================================
# 4. LOAD CATALOG IMAGES
# ============================================================

images = []

valid_metadata = []


for _, product in catalog_df.iterrows():

    image_path = str(
        product["image_path"]
    )


    if not os.path.exists(
        image_path
    ):

        print(
            "Skipping missing image:",
            image_path
        )

        continue


    try:

        image = Image.open(
            image_path
        ).convert(
            "RGB"
        )


        image = ImageOps.exif_transpose(
            image
        )


        images.append(
            image
        )


        metadata = {
            key: (
                None
                if pd.isna(value)
                else value
            )

            for key, value
            in product.to_dict().items()
        }


        valid_metadata.append(
            metadata
        )


    except Exception as error:

        print(
            f"Skipping {image_path}:",
            error
        )


if not images:
    raise ValueError(
        "No valid catalog images were found."
    )


# ====