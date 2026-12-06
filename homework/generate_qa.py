import json
from pathlib import Path

import fire
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

# Define object type mapping
OBJECT_TYPES = {
    1: "Kart",
    2: "Track Boundary",
    3: "Track Element",
    4: "Special Element 1",
    5: "Special Element 2",
    6: "Special Element 3",
}

# Define colors for different object types (RGB format)
COLORS = {
    1: (0, 255, 0),  # Green for karts
    2: (255, 0, 0),  # Blue for track boundaries
    3: (0, 0, 255),  # Red for track elements
    4: (255, 255, 0),  # Cyan for special elements
    5: (255, 0, 255),  # Magenta for special elements
    6: (0, 255, 255),  # Yellow for special elements
}

# Original image dimensions for the bounding box coordinates
ORIGINAL_WIDTH = 600
ORIGINAL_HEIGHT = 400

import random
random.seed(42)


QUESTION_TEMPLATES = {
    "kart_count": [
        "How many karts are there in the scenario?",
        "How many karts are visible in the image?",
        "What is the total number of visible karts?"
    ],
    "track": [
        "What track is this?",
        "What track is shown in the image?",
        "Which track is the race taking place on?"
    ],
    "ego": [
        "What kart is the ego car?",
        "Which kart am I controlling?",
        "What is the name of the ego kart?"
    ],
    "horizontal": [
        "Is {kart} to the left or right of the ego car?",
        "Where is {kart} positioned horizontally relative to the ego car?"
    ],
    "vertical": [
        "Is {kart} in front of or behind the ego car?",
        "Where is {kart} positioned relative to the ego car along the track?"
    ],
    "spatial": [
        "Where is {kart} relative to the ego car?",
        "What is the position of {kart} relative to the ego car?"
    ],
    "directional_count": [
        "How many karts are {direction} of the ego car?"
    ]
}


from functools import lru_cache
import json


@lru_cache(maxsize=6000)
def load_info(info_path: str):
    with open(info_path) as f:
        return json.load(f)

def extract_frame_info(image_path: str) -> tuple[int, int]:
    """
    Extract frame ID and view index from image filename.

    Args:
        image_path: Path to the image file

    Returns:
        Tuple of (frame_id, view_index)
    """
    filename = Path(image_path).name
    # Format is typically: XXXXX_YY_im.png where XXXXX is frame_id and YY is view_index
    parts = filename.split("_")
    if len(parts) >= 2:
        frame_id = int(parts[0], 16)  # Convert hex to decimal
        view_index = int(parts[1])
        return frame_id, view_index
    return 0, 0  # Default values if parsing fails


def draw_detections(
    image_path: str, info_path: str, font_scale: float = 0.5, thickness: int = 1, min_box_size: int = 5
) -> np.ndarray:
    """
    Draw detection bounding boxes and labels on the image.

    Args:
        image_path: Path to the image file
        info_path: Path to the corresponding info.json file
        font_scale: Scale of the font for labels
        thickness: Thickness of the bounding box lines
        min_box_size: Minimum size for bounding boxes to be drawn

    Returns:
        The annotated image as a numpy array
    """
    # Read the image using PIL
    pil_image = Image.open(image_path)
    if pil_image is None:
        raise ValueError(f"Could not read image at {image_path}")

    # Get image dimensions
    img_width, img_height = pil_image.size

    # Create a drawing context
    draw = ImageDraw.Draw(pil_image)

    # Read the info.json file
    info = load_info(str(info_path))

    # Extract frame ID and view index from image filename
    _, view_index = extract_frame_info(image_path)

    # Get the correct detection frame based on view index
    if view_index < len(info["detections"]):
        frame_detections = info["detections"][view_index]
    else:
        print(f"Warning: View index {view_index} out of range for detections")
        return np.array(pil_image)

    # Calculate scaling factors
    scale_x = img_width / ORIGINAL_WIDTH
    scale_y = img_height / ORIGINAL_HEIGHT

    # Draw each detection
    for detection in frame_detections:
        class_id, track_id, x1, y1, x2, y2 = detection
        class_id = int(class_id)
        track_id = int(track_id)

        if class_id != 1:
            continue

        # Scale coordinates to fit the current image size
        x1_scaled = int(x1 * scale_x)
        y1_scaled = int(y1 * scale_y)
        x2_scaled = int(x2 * scale_x)
        y2_scaled = int(y2 * scale_y)

        # Skip if bounding box is too small
        if (x2_scaled - x1_scaled) < min_box_size or (y2_scaled - y1_scaled) < min_box_size:
            continue

        if x2_scaled < 0 or x1_scaled > img_width or y2_scaled < 0 or y1_scaled > img_height:
            continue

        # Get color for this object type
        if track_id == 0:
            color = (255, 0, 0)
        else:
            color = COLORS.get(class_id, (255, 255, 255))

        # Draw bounding box using PIL
        draw.rectangle([(x1_scaled, y1_scaled), (x2_scaled, y2_scaled)], outline=color, width=thickness)

    # Convert PIL image to numpy array for matplotlib
    return np.array(pil_image)




def extract_kart_objects(
    info_path: str,
    view_index: int,
    img_width: int = 150,
    img_height: int = 100,
    min_box_size: int = 5
) -> list:

    info = load_info(str(info_path))

    if view_index >= len(info["detections"]):
        return []

    detections = info["detections"][view_index]
    kart_objects = []

    scale_x = img_width / ORIGINAL_WIDTH
    scale_y = img_height / ORIGINAL_HEIGHT

    for detection in detections:
        class_id, track_id, x1, y1, x2, y2 = detection

        if int(class_id) != 1:
            continue

        track_id = int(track_id)

        if track_id < 0 or track_id >= len(info["karts"]):
            continue

        # Scale bounding box
        x1, x2 = x1 * scale_x, x2 * scale_x
        y1, y2 = y1 * scale_y, y2 * scale_y

        # Clip to image boundaries
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(img_width, x2)
        y2 = min(img_height, y2)

        # Filter invalid or very small boxes
        if x2 - x1 < min_box_size or y2 - y1 < min_box_size:
            continue

        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2

        kart_objects.append({
            "instance_id": track_id,
            "kart_name": info["karts"][track_id],
            "center": (center_x, center_y),
            "is_ego": track_id == view_index
        })

    return kart_objects

def extract_track_info(info_path: str) -> str:
    info = load_info(str(info_path))
    return info["track"]



def generate_qa_pairs(
    info_path: str,
    view_index: int,
    img_width: int = 150,
    img_height: int = 100
) -> list:

    info = load_info(info_path)

    karts = extract_kart_objects(
        info_path,
        view_index,
        img_width,
        img_height
    )

    qa_pairs = []

    def add(question_type, answer, **kwargs):
        question = random.choice(QUESTION_TEMPLATES[question_type])
        question = question.format(**kwargs)

        qa_pairs.append({
            "question_type": question_type,
            "question": question,
            "answer": str(answer)
        })

    # 1. Track identification
    add("track", extract_track_info(info_path))

    # 2. Ego identification from metadata
    if 0 <= view_index < len(info["karts"]):
        ego_name = info["karts"][view_index]
        add("ego", ego_name)

    # 3. Total visible kart count
    add("kart_count", len(karts))

    # 4. Spatial questions require a detected ego kart
    ego = next(
        (k for k in karts if k["is_ego"]),
        None
    )

    if ego is None:
        return qa_pairs

    ego_x, ego_y = ego["center"]

    opponents = [k for k in karts if not k["is_ego"]]

    # 5. Determine directional relationships
    directions = {
        "left": [],
        "right": [],
        "in front of": [],
        "behind": []
    }

    for kart in opponents:
        x, y = kart["center"]

        dx = x - ego_x
        dy = y - ego_y

        if dx < 0:
            directions["left"].append((abs(dx), kart))
        elif dx > 0:
            directions["right"].append((abs(dx), kart))

        if dy < 0:
            directions["in front of"].append((abs(dy), kart))
        elif dy > 0:
            directions["behind"].append((abs(dy), kart))

    # 6. Directional counts
    for direction, candidates in directions.items():
        add(
            "directional_count",
            len(candidates),
            direction=direction
        )

    # 7. Select closest opponent in each direction
    closest_by_direction = {}

    for direction, candidates in directions.items():
        if candidates:
            _, closest = min(candidates, key=lambda item: item[0])
            closest_by_direction[direction] = closest

    # 8. Generate individual horizontal/vertical questions
    for direction in ("left", "right", "in front of", "behind"):

        kart = closest_by_direction.get(direction)

        if kart is None:
            continue

        if direction in ("left", "right"):
            add(
                "horizontal",
                direction,
                kart=kart["kart_name"]
            )
        else:
            add(
                "vertical",
                direction,
                kart=kart["kart_name"]
            )

    # 9. Generate combined spatial questions for selected opponents
    selected_opponents = {
        kart["instance_id"]: kart
        for kart in closest_by_direction.values()
    }

    for kart in selected_opponents.values():
        x, y = kart["center"]

        horizontal = "left" if x < ego_x else "right"
        vertical = "front" if y < ego_y else "behind"

        add(
            "spatial",
            f"{vertical} and {horizontal}",
            kart=kart["kart_name"]
        )

    return qa_pairs

def check_qa_pairs(info_file: str, view_index: int):
    """
    Check QA pairs for a specific info file and view index.

    Args:
        info_file: Path to the info.json file
        view_index: Index of the view to analyze
    """
    # Find corresponding image file
    info_path = Path(info_file)
    base_name = info_path.stem.replace("_info", "")
    image_file = list(info_path.parent.glob(f"{base_name}_{view_index:02d}_im.jpg"))[0]

    # Visualize detections
    annotated_image = draw_detections(str(image_file), info_file)

    # Display the image
    plt.figure(figsize=(12, 8))
    plt.imshow(annotated_image)
    plt.axis("off")
    plt.title(f"Frame {extract_frame_info(str(image_file))[0]}, View {view_index}")
    plt.show()

    # Generate QA pairs
    qa_pairs = generate_qa_pairs(info_file, view_index)

    # Print QA pairs
    print("\nQuestion-Answer Pairs:")
    print("-" * 50)
    for qa in qa_pairs:
        print(f"Q: {qa['question']}")
        print(f"A: {qa['answer']}")
        print("-" * 50)


import json
from pathlib import Path
import random

def generate_dataset(data_dir: str, output_file: str):
    data_dir = Path(data_dir)
    dataset = []

    info_files = sorted(data_dir.glob("*_info.json"))

    for info_path in info_files:
        base_name = info_path.stem.replace("_info", "")

        # Each scenario has 10 camera views
        for view_index in range(10):
            image_path = (
                info_path.parent /
                f"{base_name}_{view_index:02d}_im.jpg"
            )

            if not image_path.exists():
                continue

            qa_pairs = generate_qa_pairs(
                str(info_path),
                view_index
            )

            for qa in qa_pairs:
                dataset.append({
                    "image_file": f"{info_path.parent.name}/{image_path.name}",
                    "question": qa["question"],
                    "answer": qa["answer"],
                    "question_type": qa["question_type"]
                })

    random.shuffle(dataset)

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        json.dump(dataset, f, indent=2)

    print(f"Generated {len(dataset)} QA pairs")
    print(f"Saved to {output_path}")

def main():
    fire.Fire({
        "check": check_qa_pairs,
        "generate": generate_dataset,
    })


if __name__ == "__main__":
    main()
