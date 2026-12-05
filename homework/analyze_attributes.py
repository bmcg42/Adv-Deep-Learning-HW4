
import json
from pathlib import Path
from collections import Counter

from homework.generate_qa import extract_kart_objects, extract_track_info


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

    for info_path in info_files:
        track = extract_track_info(str(info_path))

        base_name = info_path.stem.replace("_info", "")

        for view_index in range(10):
            image_files = list(
                info_path.parent.glob(
                    f"{base_name}_{view_index:02d}_im.*"
                )
            )

            if not image_files:
                continue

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

    # Print results
    for attribute, counts in frequencies.items():
        total = sum(counts.values())

        print(f"\n{'=' * 45}")
        print(f"{attribute.upper()} (Total: {total})")
        print("=" * 45)

        for value, count in counts.most_common():
            percentage = count / total * 100 if total else 0
            print(f"{str(value):25s} {count:8d} ({percentage:5.1f}%)")


if __name__ == "__main__":
    import fire
    fire.Fire(analyze_attributes)
