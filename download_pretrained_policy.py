import argparse
from dataclasses import dataclass
from pathlib import Path

from dextoolbench.data_paths import OFFICIAL_POLICY
from dextoolbench.download import DEFAULT_DOWNLOAD_URL, download_and_extract_zip

DEFAULT_DATA_FOLDER = OFFICIAL_POLICY


@dataclass
class DownloadArgs:
    """Download the official KUKA/Sharpa policy and configuration."""

    download_url: str = DEFAULT_DOWNLOAD_URL
    data_folder: Path = DEFAULT_DATA_FOLDER

    @property
    def download_url_no_trailing_slash(self) -> str:
        if self.download_url.endswith("/"):
            return self.download_url[:-1]
        return self.download_url


def run_download(args: DownloadArgs) -> None:
    url = f"{args.download_url_no_trailing_slash}/pretrained_policy.zip"
    download_and_extract_zip(
        url,
        args.data_folder.parent,
        folder_name=args.data_folder.name,
        required=("config.yaml", "model.pth"),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=DownloadArgs.__doc__)
    parser.add_argument(
        "--download-url", "--download_url", default=DEFAULT_DOWNLOAD_URL
    )
    parser.add_argument(
        "--data-folder", "--data_folder", type=Path, default=DEFAULT_DATA_FOLDER
    )
    run_download(DownloadArgs(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
