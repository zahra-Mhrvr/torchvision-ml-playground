from pathlib import Path

PROJECT_NAME = "TorchVision-ML-Playground"

structure = {
    "src/data": ["datasets.py", "transforms.py", "dataloader.py"],
    "src/models": ["base_model.py", "resnet.py"],
    "src/training": ["train.py", "trainer.py"],
    "src/evaluation": ["evaluate.py"],
    "src/utils": ["metrics.py", "visualization.py"],
    "src": ["config.py"],
    "notebooks": ["exploration.ipynb"],
    "data/raw": [],
    "data/processed": [],
    "data/external": [],
    "experiments/exp_001_baseline": [],
    "tests": [],
}

root_files = ["requirements.txt", ".gitignore", "README.md", "main.py"]


def create_file(path: Path):
    if not path.exists():
        path.touch()


def create_structure():
    base_path = Path(PROJECT_NAME)

    # Create root directory
    base_path.mkdir(exist_ok=True)

    # Create folder structure + files
    for folder, files in structure.items():
        folder_path = base_path / folder
        folder_path.mkdir(parents=True, exist_ok=True)

        for file in files:
            create_file(folder_path / file)

    # Create root-level files
    for file in root_files:
        create_file(base_path / file)

    print(f"\nProject '{PROJECT_NAME}' scaffold created successfully.")


if __name__ == "__main__":
    create_structure()