
from pathlib import Path
from collections import Counter
from tqdm.auto import tqdm

from homework.generate_qa import (
    extract_kart_objects,
    extract_track_info,
)


def analyze_attributes(data_dir: str):
    data_dir = Path(data_dir)

    frequencies = {
        "track": Counter(),
        "ego_kart": Counter(),
        "visible_kart_count": Counter(),
        "other_kart": Counter(),
        "horizontal_position": Counter(),
        "vertical_position": Counter(),
    }

    info_files = sorted(data_dir.glob("*_info.json"))

    print(f"Found {len(info_files)} scenarios.")
    print(f"Processing approximately {len(info_files) * 10:,} views.")

    for info_path in tqdm(info_files, desc="Analyzing scenarios"):
        track = extract_track_info(str(info_path))

        # Process all 10 camera views
        for view_index in range(10):
            karts = extract_kart_objects(
                str(info_path),
                view_index
            )

            ego = next(
                (k for k in karts if k["is_center_kart"]),
                None
            )

            if ego is None:
                continue

            others = [
                k for k in karts
                if not k["is_center_kart"]
            ]

            frequencies["track"][track] += 1
            frequencies["ego_kart"][ego["kart_name"]] += 1
            frequencies["visible_kart_count"][len(karts)] += 1

            ego_x, ego_y = ego["center"]

            for kart in others:
                frequencies["other_kart"][kart["kart_name"]] += 1

                x, y = kart["center"]

                horizontal = "left" if x < ego_x else "right"
                vertical = "higher" if y < ego_y else "lower"

                frequencies["horizontal_position"][horizontal] += 1
                frequencies["vertical_position"][vertical] += 1

    # Display results
    for attribute, counts in frequencies.items():
        total = sum(counts.values())

        print(f"\n{'=' * 50}")
        print(f"{attribute.upper()} (Total: {total:,})")
        print("=" * 50)

        for value, count in counts.most_common():
            percentage = count / total * 100 if total else 0

            print(
                f"{str(value):25s} "
                f"{count:8,d} "
                f"({percentage:5.1f}%)"
            )


if __name__ == "__main__":
    import fire
    fire.Fire(analyze_attributes)
