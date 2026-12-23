<p align="center"><img src="release/v0/assets/glaux.jpg" alt="Glaux: a statue of Athena with her owl, under a night sky" width="100%"></p>

# Glaux

A Christmas project: train an image model in Google Colab on photos of 3 or 4 things on your desk, then run it live on a Raspberry Pi 4 Model B with a USB camera, and on your iPad as the Glaux app.

| File | What it's for |
|---|---|
| `image-classifier.ipynb` | The Colab notebook. It trains the model and explains each idea on the way: pixels, convolutions, one training step by hand, overfitting, quantization. |
| `pi/capture.py` | Takes training photos with the Pi's camera. |
| `pi/classify.py` | Runs the trained model on the camera and says what it sees. |
| `pi/camera.py` | Camera and browser-preview code that both scripts use. |
| `pi/requirements.txt` | The three Python packages the Pi needs. |
| `ipad/` | Glaux, the iPad app: an Xcode project that runs the model on the iPad's camera. See step 6. |
| `release/` | What goes on Hugging Face: one folder per version with its model card and pictures, and how to upload it. |
| `.github/workflows/ipad-build.yml`, `ci/` | A build check: whenever `ipad/` changes, GitHub builds the app with Xcode on a Mac, once without a model and once with a tiny test model. |

**The order:** set up the Pi → take photos → train in Colab → copy the model to the Pi → run it. The iPad (step 6) works any time after training.

You can also start with step 3: the notebook runs on demo flower photos, so you can see it all work before taking any photos.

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

## 2 · Take photos

Photos from the Pi's own camera work best, because the model learns what *that* camera's pictures look like: its colours, its blur, its view of your desk. Phone photos also work.

```bash
python capture.py mug --web
```

Open the address it prints (like `http://raspberrypi.local:8000`) on your Mac or phone. The white square is what the model sees. Aim, press Enter in the terminal, and keep moving the object for 30 seconds: turn it, tilt it, move it closer and further. It takes 60 photos, one every half second.

Do this for each object, then for **`nothing`**: the empty desk, your hand, random clutter. Without a `nothing` class the model has to call an empty desk one of your objects.

```bash
python capture.py pen --web
python capture.py mouse --web
python capture.py nothing --web
```

Aim for 60 to 100 photos per object, in two or three rounds with a different background or light each time. Photos land in `photos/<object>/`; running the same object again adds to its folder.

**Get them into Google Drive.** On the Pi: `cd ~/vision && zip -r desk-objects.zip photos`. On your Mac: `scp pi@raspberrypi.local:~/vision/desk-objects.zip .`, then upload `desk-objects.zip` to a `robotics` folder in Google Drive.

With phone photos instead: make one folder per object (named `mug`, `pen`, …), put them all in a folder called `desk-objects`, and upload that to `My Drive/robotics/`. iPhone `.heic` photos are fine.

## 3 · Train in Colab

1. Go to [colab.research.google.com](https://colab.research.google.com), **File → Upload notebook**, and pick `image-classifier.ipynb`.
2. **Runtime → Change runtime type → T4 GPU.**
3. In the **Settings** cell (Part 1), set `DATA_SOURCE = "drive"` and point `DRIVE_PATH` at your zip or folder. (Leave `"demo"` for a first run on flower photos.)
4. **Runtime → Run all.** Allow Google Drive access when it asks. It takes about 15 minutes, well under one compute unit. Better: run one cell at a time and read as you go.
5. The last cell downloads `pi_bundle.zip`, and also saves a copy to `My Drive/robotics/`.
6. **Runtime → Disconnect and delete runtime**, so the GPU stops using units.

## 4 · Run it on the Pi

On your Mac:

```bash
scp pi_bundle.zip pi@raspberrypi.local:~/vision/
```

On the Pi:

```bash
cd ~/vision
unzip -o pi_bundle.zip -d model
source .venv/bin/activate
python classify.py --web
```

It prints a line each time the answer changes, and every 5 seconds how fast it's going:

```
model_int8.onnx: mouse, mug, nothing, pen. Press Ctrl+C to stop.
21:04:11  nothing  (97%)
21:04:15  mug  (94%)
          14.8 frames/s, model 38 ms per frame
```

(Those numbers are made up to show the layout; yours will differ.) Open the printed address to watch the camera with the label on top.

**Useful options**

| Command | What it does |
|---|---|
| `python classify.py` | Terminal only, no preview |
| `python classify.py --source test.jpg` | Classify one photo and print the top 3 guesses |
| `python classify.py --model model/model_fp32.onnx` | The float32 model, to compare speed with int8 |
| `--threshold 0.8` | Say "not sure" unless at least 80% confident (default 60%) |
| `--smooth 0` | React to every frame instantly; higher (like `0.8`) is steadier |
| `--threads 2` | Use 2 of the 4 cores, which runs cooler |

## 5 · Make it better

When it gets something wrong on the Pi, that's data. Take more photos of that object *with the Pi, in that spot and that light* (`python capture.py mug` adds to the folder), zip and upload again, run the notebook again, and copy the new bundle over. Deploy, find mistakes, collect, retrain: that loop is how real vision systems improve.

## 6 · Run it on your iPad (Glaux)

The same model, on the iPad Air's camera, running on the M2 chip's Neural Engine. You need the Mac with **Xcode 16 or newer** (free, from the Mac App Store), the iPad, a USB-C cable and your Apple ID. No paid developer account.

**Get the model.** Run the notebook through **Part 13**. It downloads `glaux_ipad_model.zip` and saves a copy to `My Drive/robotics/`. Double-click the zip on your Mac: out comes `GlauxModel.mlpackage`.

**Put it in the app.**

1. Get this repository onto your Mac: `git clone https://github.com/Charlie0113-T/Glaux`, or **Code → Download ZIP** on GitHub.
2. Move `GlauxModel.mlpackage` into `ipad/Glaux/`, next to `ContentView.swift`. Xcode includes everything in that folder by itself. (`.gitignore` keeps the model out of git: it changes every time you retrain.)
3. Double-click `ipad/Glaux.xcodeproj` to open it in Xcode.
4. **Check the model before the app is involved.** Click `GlauxModel` in the file list on the left. Xcode shows its input (a 224 × 224 image), its outputs and your labels. In the **Preview** tab, drag in one of your photos and see its guesses. The **Performance** tab can time it on your plugged-in iPad and shows which layers run on the Neural Engine.

**Let your Mac install apps on your iPad (once).**

1. Plug the iPad into the Mac and tap **Trust** on the iPad.
2. In Xcode: **Settings → Accounts → +**, and sign in with your Apple ID.
3. Click **Glaux** at the top of the file list, then **Signing & Capabilities**, and set **Team** to your name (Personal Team). If Xcode says the bundle identifier isn't available, change `com.stickmancharles.glaux` to something else, like `com.stickmancharles.glaux2`.
4. On the iPad: **Settings → Privacy & Security → Developer Mode**, turn it on, and let it restart. The switch only shows up after Xcode has seen the iPad.

**Run it.** At the top of the Xcode window, pick your iPad as the destination and press **Run** (⌘R). The first time, the iPad may refuse with "Untrusted Developer": go to **Settings → General → VPN & Device Management**, tap your Apple ID, then **Trust**. Open Glaux again and allow the camera.

The camera fills the screen. As on the Pi's browser preview, the white square is what the model sees: the centre of each frame, shrunk to 224 × 224. Below it are the answer, the top 3 guesses, and how long each frame takes. Below 60% it says "not sure", like the Pi.

**Try this:** point it at one object and switch between **Neural Engine**, **GPU** and **CPU**. Predict first: which is fastest, and by how much? Then compare with the Pi's milliseconds per frame. (The iPad's time includes Vision cutting out and shrinking the square, so it's the whole job per frame, not only the model.) The camera button switches to the front camera.

**After you retrain:** replace `GlauxModel.mlpackage` in `ipad/Glaux/` with the new one and press Run again.

**Good to know**

- With a free Apple ID, apps from Xcode stop opening after 7 days. Plug in and press Run again; nothing is lost.
- The Simulator has no camera, so always run it on the iPad.
- The iPad's camera sees colour, sharpness and angles differently from the Pi's USB camera. If the iPad gets an object wrong that the Pi gets right, add some photos taken with the iPad to the same folders and retrain: the same loop as step 5.
- The iPad has no GPIO pins, so it can see and show but can't switch an LED or a motor. For that, the Pi stays the robot.

| What you see on the iPad | Try this |
|---|---|
| "No model yet" | `GlauxModel.mlpackage` isn't in `ipad/Glaux/`, or has another name. Fix that and press Run. Still there? Click the model in Xcode, open the File inspector (right-hand panel) and tick **Glaux** under Target Membership. |
| "Signing for Glaux requires a development team" | Pick your Personal Team (step 3 above). |
| "Glaux isn't allowed to use the camera" | iPad **Settings → Apps → Glaux → Camera**. |
| "Camera paused" | Another app has the camera, or Glaux is sharing the screen. Make Glaux full screen. |
| Wrong answers | Try the same photo in Xcode's Preview tab. Right there but wrong live? It's the light, distance or background: take iPad photos. Wrong there too? Retrain. |
| A build error that mentions `GlauxModel` | Take the model out of the folder, **Product → Clean Build Folder** (⇧⌘K), put it back, Run. |

## If something goes wrong

| What you see | Try this |
|---|---|
| `externally-managed-environment` from pip | You skipped `source .venv/bin/activate`. |
| pip finds no `onnxruntime` for your system | It's the 32-bit OS (`uname -m` says `armv7l`). Re-flash with 64-bit. |
| `Could not open '0'` | `ls /dev/video*`, unplug and replug the camera, try `--source 1`. |
| The camera stops after a while | Too little power. Use the official 3 A supply, or a powered USB hub for the camera. |
| Always says the same object | Did you include a `nothing` class? Were most training photos from a phone, in other light? Take some with the Pi in its real spot. |
| Right in Colab, wrong on the Pi | Usually lighting or background. Same fix: Pi photos from the real spot. |
| Browser page won't load | Pi and laptop must be on the same Wi-Fi. Try the Pi's IP address (`hostname -I`) instead of `raspberrypi.local`. |
| The Pi gets hot | Normal under constant load. It slows itself down at 80 °C (`vcgencmd measure_temp`). A heatsink or fan helps, or `--threads 2`. |

## Next: make it do something

`gpiozero` (already on Raspberry Pi OS) can switch an LED, a buzzer or a motor. For example, an LED on GPIO 17 that lights when the mug is in view: add `from gpiozero import LED` and `led = LED(17)` near the top of `classify.py`, then `led.value = (label == "mug")` right after the line that sets `label`. That's the first step from "sees" to "does", which is what makes it robotics. (The iPad can't do this part: no GPIO pins.)

## Acknowledgements

Thank you to my sister, Lily Tao (https://github.com/lily-luna-tao), who helped sort the training photos.
