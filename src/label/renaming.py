import os
from pathlib import Path


def rename(path: Path, check: bool=True):
    
    for dir in path.iterdir():
        for patient in dir.iterdir():
            for modality in patient.iterdir():
                if str(modality.name).endswith("Brain.nii.gz"):
                    print(str(modality.parent / modality.name))
                    print(str(modality.parent / "brain.nii.gz"))
                    if not check:
                        os.rename(str(modality.parent / modality.name), str(modality.parent / "brain.nii.gz"))

    print("done")

def main():
    path = Path("./dataset/nifti-2")
    path = Path(r"/media/sam-zmn/DEV/AI/Projects/Chronic-Subdural/dataset/temp/My labels")

    rename(path, check=True)
    rename(path, check=False)


if __name__ == "__main__":
    main()
