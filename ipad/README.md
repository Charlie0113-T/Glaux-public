# Glaux for iPad

How to set it up and run it is in step 4 of the `README.md` one folder up. What's in here:

| File | What it does |
|---|---|
| `Glaux.xcodeproj` | The Xcode project. Double-click it to open. |
| `Glaux/GlauxModel.mlpackage` | The model. Not in git: download it from [EchoForgeEF/Glaux-v0](https://huggingface.co/EchoForgeEF/Glaux-v0) (step 4). |
| `Glaux/GlauxApp.swift` | Starts the app. |
| `Glaux/ContentView.swift` | The screen: the camera, the white square, the panel with the answer. |
| `Glaux/AppModel.swift` | What the screen shows, the Neural Engine / GPU / CPU switch, and "not sure" below 60%. |
| `Glaux/CameraFeed.swift` | The camera: the preview, the frames for the model, and keeping both upright. |
| `Glaux/Recognizer.swift` | Runs the model on each frame with Vision, and smooths the answers over recent frames. |

It does the same job as the Pi's `classify.py`, split up differently:

| On the Pi (`classify.py`) | In Glaux |
|---|---|
| `preprocess()`: centre square, resize, ÷255, MEAN, STD | Vision cuts out the centre square and shrinks it (`.centerCrop`); the model divides by 255 and applies MEAN and STD itself |
| `softmax()` | inside the model |
| `--smooth 0.5` | `smoothing` in `Recognizer.swift` |
| `--threshold 0.6` | `threshold` in `AppModel.swift` |
| `--threads`, int8 or fp32 model | the Neural Engine / GPU / CPU switch |
