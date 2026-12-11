# legacy-v1: superseded image-level experiments

**Not comparable to the current results.** These notebooks produced the numbers in the
Research Square preprint (doi:10.21203/rs.3.rs-6768159/v1) and in the earlier version of
this repository (`README_v1.md`). They split BUS-BRA (and BUSI) **at the image level**, so
images of one patient can appear in both training and evaluation sets (60.6% of test images
in the rebuilt v1 split share a patient with training), and the scores are validation-set
scores. Kept unchanged for reference; the current pipeline is `experiments/v2/`.
