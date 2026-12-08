# nn_segmentation_ct

Research software, not clinically validated. Python and tests run exclusively in Conda mi during development. Never modify Data/Originales, historical sources or frozen checkpoints. main.py is ONLY for training owned U-Net5/PelviNeXt-A/C; datasets, evaluation, pretrained benchmarks, inference and DICOM each have independent entrypoints.

Use repository-relative paths. No symlinks or runtime imports to another project. Unknown labels never become background: apply loss_valid per channel/slice/voxel. CT inference never reads expert masks, loss_valid or RTSTRUCT. Strict physical2.5D context is default; replicated edges are explicit experimental predictions.

Data, model weights, generated patient outputs and private manifests are excluded from Git. Never publish automatically. No long training or external-model fine-tuning in acceptance tests. Preserve traceability, report actual test failures and keep TPS/clinical acceptance pending.
