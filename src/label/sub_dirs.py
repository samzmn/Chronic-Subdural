import os
from pathlib import Path

def create_nifti_dirs_schema(dicom_base="./dataset/dicom", nifti_base="./dataset/nifti"):
    for patient_id in os.listdir(dicom_base):
        if os.path.isdir(os.path.join(dicom_base, patient_id)) and not os.path.exists(os.path.join(nifti_base, patient_id)):
            os.makedirs(os.path.join(nifti_base, patient_id), exist_ok=True)
            for modality in os.listdir(os.path.join(dicom_base, patient_id)):
                if os.path.isdir(os.path.join(dicom_base, patient_id, modality)):
                    if modality.find("chest") != -1:
                        os.makedirs(os.path.join(nifti_base, patient_id, modality.replace("+chest", "")), exist_ok=True)
                    else:
                        os.makedirs(os.path.join(nifti_base, patient_id, modality), exist_ok=True)

if __name__ == "__main__":
    # create_nifti_dirs_schema("/media/sam-zmn/dr shahmaghz/4- Medical/CSDH", "/media/sam-zmn/dr shahmaghz/4- Medical/CSDH-nifti")
    create_nifti_dirs_schema()
    