import pandas as pd

labels = pd.read_csv("./dataset/labels_analized.csv")
labels.sort_values("PatientID", inplace=True)
print(labels.keys())

segmentations = pd.read_csv("./dataset/cropped_out/out.csv")
segmentations.sort_values("PatientID", inplace=True)
print(segmentations.keys())

mls_abs_error = abs(labels["mean_midline_shift"] - segmentations["MeanMidlineShift"])
print(mls_abs_error.mean())

hbr_abs_error = abs(labels["hem_brain_ratio"] - segmentations["HemBrainRatio"])
print(hbr_abs_error.mean())

vbr_abs_error = abs(labels["ven_brain_ratio"] - segmentations["VenBrainRatio"])
print(vbr_abs_error.mean())
