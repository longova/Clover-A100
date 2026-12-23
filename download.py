"""Explicit download of the supported snapshot. Serving is offline."""

import argparse
from clover_a100.checkpoint import NAME, REPO, REVISION, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default="models/" + NAME)
    args = parser.parse_args()
    from huggingface_hub import snapshot_download

    path = snapshot_download(repo_id=REPO, revision=REVISION, local_dir=args.model_dir)
    print("Verified checkpoint metadata in", verify(path))


if __name__ == "__main__":
    main()
