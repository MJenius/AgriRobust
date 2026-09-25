# AgriRobust Android client

This Android application runs the exported TorchScript classifier locally. Model and label assets are in `app/src/main/assets/`; the app does not require network inference.

The checked-in artifacts include FP32 and dynamic-INT8 exports. Dynamic INT8 quantizes the classifier linear layer; it does not convert the convolutional backbone to INT8. The project records 100% Python-reference prediction agreement on its evaluated clean test set and a separate 45.40 ms mean phone measurement on a Samsung Galaxy A14. See `experiments/runs/P08_android_deployment/metrics.json` when available locally for the recorded protocol and metadata. These deployment checks do not establish field accuracy or broad device performance.

Build prerequisites: Android SDK / Gradle and a local SDK path in an untracked `local.properties` file. The project targets SDK 34 and minimum SDK 24. Build and device timing were not rerun as part of the documentation update.
