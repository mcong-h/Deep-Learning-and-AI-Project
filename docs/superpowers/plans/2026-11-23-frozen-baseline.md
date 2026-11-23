# Frozen-label first baseline

User-authorized scope: narrowly adjudicate existing wash-symbol review, preserve the 49-class clean split, train pretrained YOLOv8n for 30 epochs, and evaluate the selected checkpoint once. No calibration or planner.

- [x] Review existing 112 sample crops and five prior recommendations. Correct only the unambiguous, wash-relevant 40C→95C validation annotation; retain ambiguous and out-of-scope rows with reasons.
- [x] Freeze label bytes, split membership and configuration with hashes. Record all decisions and before/after support. Keep original downloaded and prior prepared labels unchanged.
- [x] Add a frozen-label verification path to the existing launcher to reuse the completed audit; test changed/missing labels fail. Set patience=0 for the requested full 30 epochs. Preserve other existing hyperparameters.
- [ ] Train on MPS (CUDA unavailable), batch16/imgsz640/seed42/workers0. Preserve log, configuration, checkpoints and curves; record runtime and any hardware failure.
- [ ] Verify freeze; evaluate best checkpoint once with predeclared conf=.001, NMS IoU=.7, max_det1000. Export predictions with the same settings and class+IoU .5 matching, high confidence .8/low confidence .3.
- [ ] Save requested metrics/exports, confidence plots, example errors and a report distinguishing main from exploratory classes. Verify frozen labels again. No test-driven tuning or post-hoc relabeling.

Batch16 MPS attempt stopped after two batches and no completed epoch due severe memory pressure. Hardware choice resolved: user will train on CUDA/Colab and prohibits further local training. No held-out evaluation has run.
