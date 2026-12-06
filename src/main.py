from pathlib import Path
from label.labeling_status import analize_label_voxel_volumes
import inference

def main():
    analize_label_voxel_volumes(Path("./dataset/cropped"), Path("./dataset"))

if __name__ == "__main__":
    # inference.dataset_inference("./dataset/test_set", "./dataset/test_set_out",
    #                             visualize=False, save_out_files=False, save_log=True, verbose=False, from_start_id=0,
    #                             reference_mls_csv="./dataset/labels_analized.csv",)

    inference.dataset_inference("./dataset/cropped", "./dataset/cropped_out",
                                    visualize=True, save_out_files=False, save_log=False, verbose=True, from_start_id=6000000,
                                    reference_mls_csv="./dataset/labels_analized.csv",)
