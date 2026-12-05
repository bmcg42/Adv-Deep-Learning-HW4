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
    "A {ego} kart is racing on the {track} track. {opponents}",
    "The player's kart is {ego}, competing on {track}. {opponents}",
    "A racing scene on {track} features the player's {ego} kart. {opponents}",
    "On the {track} course, the player's {ego} kart is visible. {opponents}",
]


def generate_caption(
    info_path: str,
    view_index: int,
    img_width: int = 150,
    img_height: int = 100
) -> list:

    karts = extract_kart_objects(
        info_path, view_index, img_width, img_height
    )
    track_name = extract_track_info(info_path)

    ego = next(
        (k for k in karts if k["is_center_kart"]),
        None
    )

    if ego is None:
        return []

    others = [k for k in karts if not k["is_center_kart"]]

    if not others:
        opponent_description = random.choice([
            "No other karts are visible.",
            "The player's kart is the only visible kart.",
            "The racing scene contains no visible opponents.",
        ])
    else:
        descriptions = []

        for kart in others:
            x, y = kart["center"]
            ego_x, ego_y = ego["center"]

            horizontal = "to the left" if x < ego_x else "to the right"
            vertical = (
                "higher in the image"
                if y < ego_y
                else "lower in the image"
            )

            descriptions.append(
                f"{kart['kart_name']} is {horizontal} "
                f"and {vertical} relative to the player's kart"
            )

        opponent_description = (
            f"{len(others)} other "
            f"{'kart is' if len(others) == 1 else 'karts are'} visible. "
            + "; ".join(descriptions)
            + "."
        )

    template = random.choice(CAPTION_TEMPLATES)

    caption = template.format(
        ego=ego["kart_name"],
        track=track_name.replace("_", " "),
        opponents=opponent_description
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
