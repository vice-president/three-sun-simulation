from __future__ import annotations

import pathlib
import zipfile
import tarfile

import requests
import yaml


def _download_file(url: str, output_path: pathlib.Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        with output_path.open("wb") as f:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)


def _extract_if_needed(path: pathlib.Path, extract: bool) -> None:
    if not extract:
        return

    if path.suffix == ".zip":
        with zipfile.ZipFile(path, "r") as zf:
            zf.extractall(path.parent)
    elif path.suffixes[-2:] in [[".tar", ".gz"], [".tar", ".xz"]] or path.suffix == ".tgz":
        with tarfile.open(path, "r:*") as tf:
            tf.extractall(path.parent)


def main(config_path: str = "datasets.yaml") -> None:
    config_file = pathlib.Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"Missing config file: {config_path}")

    config = yaml.safe_load(config_file.read_text()) or {}
    datasets = config.get("datasets", [])

    if not datasets:
        print("No datasets configured in datasets.yaml")
        return

    for item in datasets:
        name = item["name"]
        url = item["url"]
        output = pathlib.Path(item.get("output", f"data/raw/{name}"))
        extract = bool(item.get("extract", False))

        print(f"Downloading {name} from {url} -> {output}")
        _download_file(url, output)
        _extract_if_needed(output, extract)
        print(f"Done: {name}")


if __name__ == "__main__":
    main()
