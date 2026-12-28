<p align="center"><img src="release/v1/assets/glaux.jpg" alt="Glaux: a statue of Athena with her owl, under a night sky" width="100%"></p>

# Glaux

A Christmas project: an image model that looks through a camera and says what it sees. I trained it in Google Colab on photos taken at home, and it runs live on a Raspberry Pi 4 Model B with a USB camera, and on an iPad as the Glaux app.

The trained model is on Hugging Face: **[EchoForgeEF/Glaux-v1](https://huggingface.co/EchoForgeEF/Glaux-v1)**. Download it and run it; there's nothing to train. The first version, [Glaux-v0](https://huggingface.co/EchoForgeEF/Glaux-v0), is still there too.

It knows 14 things, **Apple · Beer · Book · Bowl · Calculator · Filtered** (a water dispenser) **· Handsoap · Keyboard · Lamp · Lily's Monkey · Macbook · Mouse · Spoon · Yogurt**, plus **Nothing**. It learned *these* objects in *this* home, so yours may not be recognized. The [model card](https://huggingface.co/EchoForgeEF/Glaux-v1) says how well it does and what it gets wrong.

| File | What it's for |
|---|---|
| `pi/classify.py` | Runs the model on the camera and says what it sees. |
| `pi/capture.py` | Takes photos with the Pi's camera. Used here to check the camera. |
| `pi/camera.py` | Camera and browser-preview code that both scripts use. |
| `pi/requirements.txt` | The three Python packages the Pi needs. |
| `ipad/` | Glaux, the iPad app: an Xcode project that runs the model on the iPad's camera. See step 4. |
| `release/` | What goes on Hugging Face: one folder per version with its model card and pictures, and how to upload it. |
| `.github/workflows/ipad-build.yml`, `ci/` | A build check: whenever `ipad/` changes, GitHub builds the app with Xcode on a Mac, once without a model and once with a tiny test model. |

**The order:** set up the Pi → download the model → run it. The iPad (step 4) doesn't need the Pi.

Below, `pi@raspberrypi.local` stands for your Pi's user and name (whatever you type after `ssh`). Replace it with yours.

---

## 1 · Set up the Pi (once)

**Check it's the 64-bit OS.** On the Pi:

```bash
uname -m          # must say aarch64
python3 --version # 3.11 or newer
```

If it says `armv7l`, it's the 32-bit OS, and the model runtime won't install. Re-flash the card with Raspberry Pi Imager and pick **Raspberry Pi OS (64-bit)**. Lite (no desktop) is fine, since everything here works over SSH.

**Copy the scripts over.** On your Mac, in the folder that holds `pi/`:

```bash
scp -r pi pi@raspberrypi.local:~/vision
```

**Install the packages.** On the Pi:

```bash
cd ~/vision
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Raspberry Pi OS won't let `pip` install into the system Python, so the packages go in a virtual environment (`.venv`). Run `source .venv/bin/activate` again in every new terminal before using the scripts. `--system-site-packages` lets the venv also see what Raspberry Pi OS already has, such as `gpiozero` for LEDs and motors later.

**Check the camera.** Plug it in, then:

```bash
ls /dev/video*            # the camera is usually /dev/video0
python capture.py --test  # saves test.jpg
```

Copy `test.jpg` to your Mac (`scp pi@raspberrypi.local:~/vision/test.jpg .`) and check it's in focus. If the camera won't open, try `--source 1`.

## 2 · Get the model

On the Pi:

```bash
mkdir -p ~/vision/model && cd ~/vision/model
for f in model_int8.onnx model_fp32.onnx model_info.json; do
  curl -fLO "https://huggingface.co/EchoForgeEF/Glaux-v1/resolve/main/$f"
done
```

## 3 · Run it on the Pi

On the Pi:

```bash
cd ~/vision
source .venv/bin/activate
python classify.py --web
```

It prints a line each time the answer changes, and every 5 seconds how fast it's going:

```
model_int8.onnx: Apple, Beer, Book, Bowl, Calculator, Filtered, Handsoap, Keyboard, Lamp, Lily's Monkey, Macbook, Mouse, Nothing, Spoon, Yogurt. Press Ctrl+C to stop.
21:04:11  Nothing  (97%)
21:04:15  Apple  (94%)
          14.8 frames/s, model 38 ms per frame
```

(Those numbers are made up to show the layout; yours will differ.) Open the printed address (like `http://raspberrypi.local:8000`) on your Mac or phone to watch the camera with the label on top. The white square is what the model sees.

**Useful options**

| Command | What it does |
|---|---|
| `python classify.py` | Terminal only, no preview |
| `python classify.py --source test.jpg` | Classify one photo and print the top 3 guesses |
| `python classify.py --model model/model_fp32.onnx` | The float32 model, to compare speed with int8 |
| `--threshold 0.8` | Say "not sure" unless at least 80% confident (default 60%) |
| `--smooth 0` | React to every frame instantly; higher (like `0.8`) is steadier |
| `--threads 2` | Use 2 of the 4 cores, which runs cooler |

## 4 · Run it on your iPad (Glaux)

The same model, on an iPad's camera. On an iPad Air (M2) it runs on the Neural Engine. You need a Mac with **Xcode 16 or newer** (free, from the Mac App Store), the iPad, a USB-C cable and your Apple ID. No paid developer account.

**Get the code and the model.** In Terminal on your Mac (the second command needs [Homebrew](https://brew.sh)):

```bash
git clone https://github.com/Charlie0113-T/Glaux-public
brew install hf
cd Glaux-public
hf download EchoForgeEF/Glaux-v1 --include "GlauxModel.mlpackage/*" --local-dir ipad/Glaux
```

**Open it.**

1. The model is now in `ipad/Glaux/`, next to `ContentView.swift`. Xcode includes everything in that folder by itself. (`.gitignore` keeps the model out of git.)
2. Double-click `ipad/Glaux.xcodeproj` to open it in Xcode.
3. **Check the model before the app is involved.** Click `GlauxModel` in the file list on the left. Xcode shows its input (a 224 × 224 image), its outputs and its labels. In the **Preview** tab, drag in a photo and see its guesses. The **Performance** tab can time it on your plugged-in iPad and shows which layers run on the Neural Engine.

**Let your Mac install apps on your iPad (once).**

1. Plug the iPad into the Mac and tap **Trust** on the iPad.
2. In Xcode: **Settings → Accounts → +**, and sign in with your Apple ID.
3. Click **Glaux** at the top of the file list, then **Signing & Capabilities**, and set **Team** to your name (Personal Team). If Xcode says the bundle identifier isn't available, change `com.stickmancharles.glaux` to something else, like `com.stickmancharles.glaux2`.
4. On the iPad: **Settings → Privacy & Security → Developer Mode**, turn it on, and let it restart. The switch only shows up after Xcode has seen the iPad.

**Run it.** At the top of the Xcode window, pick your iPad as the destination and press **Run** (⌘R). The first time, the iPad may refuse with "Untrusted Developer": go to **Settings → General → VPN & Device Management**, tap your Apple ID, then **Trust**. Open Glaux again and allow the camera.

The camera fills the screen. As on the Pi's browser preview, the white square is what the model sees: the centre of each frame, shrunk to 224 × 224. Below it are the answer, the top 3 guesses, and how long each frame takes. Below 60% it says "not sure", like the Pi.

**Try this:** point it at one object and switch between **Neural Engine**, **GPU** and **CPU**. Predict first: which is fastest, and by how much? Then compare with the Pi's milliseconds per frame. (The iPad's time includes Vision cutting out and shrinking the square, so it's the whole job per frame, not only the model.) The camera button switches to the front camera.

**Good to know**

- With a free Apple ID, apps from Xcode stop opening after 7 days. Plug in and press Run again; nothing is lost.
- The Simulator has no camera, so always run it on the iPad.
- The iPad has no GPIO pins, so it can see and show but can't switch an LED or a motor. For that, the Pi stays the robot.

| What you see on the iPad | Try this |
|---|---|
| "No model yet" | `GlauxModel.mlpackage` isn't in `ipad/Glaux/`, or has another name. Fix that and press Run. Still there? Click the model in Xcode, open the File inspector (right-hand panel) and tick **Glaux** under Target Membership. |
| "Signing for Glaux requires a development team" | Pick your Personal Team (step 3 above). |
| "Glaux isn't allowed to use the camera" | iPad **Settings → Apps → Glaux → Camera**. |
| "Camera paused" | Another app has the camera, or Glaux is sharing the screen. Make Glaux full screen. |
| Wrong answers | It only knows the objects listed at the top, as they looked at home. Try the same photo in Xcode's Preview tab. |
| A build error that mentions `GlauxModel` | Take the model out of the folder, **Product → Clean Build Folder** (⇧⌘K), put it back, Run. |

## If something goes wrong

| What you see | Try this |
|---|---|
| `externally-managed-environment` from pip | You skipped `source .venv/bin/activate`. |
| pip finds no `onnxruntime` for your system | It's the 32-bit OS (`uname -m` says `armv7l`). Re-flash with 64-bit. |
| `Could not open '0'` | `ls /dev/video*`, unplug and replug the camera, try `--source 1`. |
| The camera stops after a while | Too little power. Use the official 3 A supply, or a powered USB hub for the camera. |
| Wrong answers | It only knows the objects listed at the top, as they looked at home. See the [model card](https://huggingface.co/EchoForgeEF/Glaux-v1). |
| `Need ... model_int8.onnx` | The model isn't in `~/vision/model/`. Do step 2. |
| Browser page won't load | Pi and laptop must be on the same Wi-Fi. Try the Pi's IP address (`hostname -I`) instead of `raspberrypi.local`. |
| The Pi gets hot | Normal under constant load. It slows itself down at 80 °C (`vcgencmd measure_temp`). A heatsink or fan helps, or `--threads 2`. |

## Next: make it do something

`gpiozero` (already on Raspberry Pi OS) can switch an LED, a buzzer or a motor. For example, an LED on GPIO 17 that lights when an apple is in view: add `from gpiozero import LED` and `led = LED(17)` near the top of `classify.py`, then `led.value = (label == "Apple")` right after the line that sets `label`. That's the first step from "sees" to "does", which is what makes it robotics. (The iPad can't do this part: no GPIO pins.)

## Acknowledgements

Thank you to my sister, Lily Tao (https://github.com/lily-luna-tao), who helped sort the training photos.

## License

Copyright 2026 Charles Tao. The code is under the [Apache License 2.0](LICENSE), the same as the model on Hugging Face. The model starts from torchvision's pretrained weights, which are BSD 3-Clause ([copy](release/v1/LICENSE-torchvision.txt)).
