from pathlib import Path

import fire
from matplotlib import pyplot as plt

from .generate_qa import (
    draw_detections,
    extract_kart_objects,
    extract_track_info,
)

import random
random.seed(42)

CAPTION_TEMPLATES = [
    "A {ego} kart is racing on the {track} track with {count} other karts visible. {relative}",

    "On the {track} track, the player's {ego} kart is racing alongside {count} opponents. {relative}",

    "The racing scene shows a {ego} kart on {track}, with {count} other karts nearby. {relative}",

    "A race is underway on {track}. The player's kart is a {ego}, and {count} other karts are visible. {relative}",

    "The {ego} kart navigates the {track} course among {count} other racers. {relative}",
]

def generate_caption(
    info_path: str,
    view_index: int,
    img_width: int = 150,
    img_height: int = 100
) -> list:

    # Extract information
    karts = extract_kart_objects(
        info_path,
        view_index,
        img_width,
        img_height
    )

    track_name = extract_track_info(info_path)

    # Identify ego kart
    ego_kart = next(
        (kart for kart in karts if kart["is_center_kart"]),
        None
    )

    if ego_kart is None:
        return []

    ego_name = ego_kart["kart_name"]

    # Count other visible karts
    other_karts = [
        kart for kart in karts
        if not kart["is_center_kart"]
    ]

    count = len(other_karts)

    # Describe relative positions
    relative_descriptions = []

    ego_x, ego_y = ego_kart["center"]

    for kart in other_karts:
        name = kart["kart_name"]
        x, y = kart["center"]

        horizontal = "to the left" if x < ego_x else "to the right"

        vertical = "higher in the image than" if y < ego_y else "lower in the image than"

        relative_descriptions.append(
            f"A {name} kart is {horizontal} and {vertical} the player's kart."
        )

    relative = (
        " ".join(relative_descriptions)
        if relative_descriptions
        else "No other karts are visible nearby."
    )

    # Generate varied caption
    template = random.choice(CAPTION_TEMPLATES)

    caption = template.format(
        ego=ego_name,
        track=track_name,
        count=count,
        relative=relative
    )

    return [caption]


def check_caption(info_file: str, view_index: int):
    captions = generate_caption(info_file, view_index)

    print("\nCaption:")
    print("-" * 50)
    for i, caption in enumerate(captions):
        print(f"{i + 1}. {caption}")
        print("-" * 50)

    info_path = Path(info_file)
    base_name = info_path.stem.replace("_info", "")
    image_file = list(info_path.parent.glob(f"{base_name}_{view_index:02d}_im.jpg"))[0]

    annotated_image = draw_detections(str(image_file), info_file)

    plt.figure(figsize=(12, 8))
    plt.imshow(annotated_image)
    plt.axis("off")
    plt.title(f"Frame {extract_frame_info(str(image_file))[0]}, View {view_index}")
    plt.show()


import json
import random
from pathlib import Path


def generate_caption_dataset(data_dir: str, output_file: str):
    data_dir = Path(data_dir)
    dataset = []

    info_files = sorted(data_dir.glob("*_info.json"))

    for info_path in info_files:
        base_name = info_path.stem.replace("_info", "")

        # Each scenario has 10 camera views
        for view_index in range(10):
            image_files = list(
                info_path.parent.glob(
                    f"{base_name}_{view_index:02d}_im.*"
                )
            )

            if not image_files:
                continue

            image_path = image_files[0]

            captions = generate_caption(
                str(info_path),
                view_index
            )

            for caption in captions:
                dataset.append({
                    "image_file": (
                        f"{data_dir.name}/{image_path.name}"
                    ),
                    "caption": caption
                })

    random.shuffle(dataset)

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        json.dump(dataset, f, indent=2)

    print(f"Generated {len(dataset)} image-caption pairs.")
    print(f"Saved to {output_path}")

def main():
    fire.Fire({
        "check": check_caption,
        "generate": generate_caption_dataset,
    })


if __name__ == "__main__":
    main()
