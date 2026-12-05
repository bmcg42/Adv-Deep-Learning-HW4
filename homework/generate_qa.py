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
    with open(info_path) as f:
        info = json.load(f)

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

    with open(info_path) as f:
        info = json.load(f)

    detections = info["detections"][view_index]
    kart_objects = []

    # Scale coordinates from original 600x400 resolution
    scale_x = img_width / ORIGINAL_WIDTH
    scale_y = img_height / ORIGINAL_HEIGHT

    for detection in detections:
        class_id, track_id, x1, y1, x2, y2 = detection

        # Only process karts
        if class_id != 1:
            continue

        # Scale bounding box
        x1, x2 = x1 * scale_x, x2 * scale_x
        y1, y2 = y1 * scale_y, y2 * scale_y

        # Filter small or out-of-image detections
        if (x2 - x1) < min_box_size or (y2 - y1) < min_box_size:
            continue

        if x2 < 0 or x1 > img_width or y2 < 0 or y1 > img_height:
            continue

        # Calculate center
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2

        kart_objects.append({
            "instance_id": track_id,
            "kart_name": info["karts"][track_id],
            "center": (center_x, center_y),
            "is_center_kart": False
        })

    # Identify kart closest to image center
    image_center = (img_width / 2, img_height / 2)

    if kart_objects:
        center_kart = min(
            kart_objects,
            key=lambda kart: (
                (kart["center"][0] - image_center[0]) ** 2
                + (kart["center"][1] - image_center[1]) ** 2
            )
        )
        center_kart["is_center_kart"] = True

    return kart_objects

def extract_track_info(info_path: str) -> str:
    with open(info_path) as f:
        info = json.load(f)

    return info["track"]


def generate_qa_pairs(
    info_path: str,
    view_index: int,
    img_width: int = 150,
    img_height: int = 100
) -> list:

    karts = extract_kart_objects(
        info_path, view_index, img_width, img_height
    )

    track = extract_track_info(info_path)

    qa_pairs = []

    def add(question, answer):
        qa_pairs.append({
            "question": question,
            "answer": str(answer)
        })

    if not karts:
        return qa_pairs

    ego = next(k for k in karts if k["is_center_kart"])
    opponents = [k for k in karts if not k["is_center_kart"]]

    # 1. Ego kart
    add("What kart is the ego car?", ego["kart_name"])

    # 2. Total visible karts
    add("How many karts are there in the scenario?", len(karts))

    # 3. Track
    add("What track is this?", track)

    left = right = front = behind = 0

    # 4. Relative positions
    for kart in opponents:
        name = kart["kart_name"]

        dx = kart["center"][0] - ego["center"][0]
        dy = kart["center"][1] - ego["center"][1]

        horizontal = "left" if dx < 0 else "right"
        vertical = "in front of" if dy < 0 else "behind"

        left += dx < 0
        right += dx > 0
        front += dy < 0
        behind += dy > 0

        add(
            f"Is {name} to the left or right of the ego car?",
            horizontal
        )

        add(
            f"Is {name} in front of or behind the ego car?",
            vertical
        )

        add(
            f"Where is {name} relative to the ego car?",
            f"{horizontal} and {vertical}"
        )

    # 5. Counting
    add("How many karts are to the left of the ego car?", left)
    add("How many karts are to the right of the ego car?", right)
    add("How many karts are in front of the ego car?", front)
    add("How many karts are behind the ego car?", behind)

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


"""
Usage Example: Visualize QA pairs for a specific file and view:
   python generate_qa.py check --info_file ../data/valid/00000_info.json --view_index 0

You probably need to add additional commands to Fire below.
"""


def main():
    fire.Fire({"check": check_qa_pairs})


if __name__ == "__main__":
    main()
