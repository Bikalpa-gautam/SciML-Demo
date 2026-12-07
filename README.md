# Concrete defect recognition: live demo website

Upload a photo of concrete, or point the camera at it. Our **own CNN** and the fine-tuned **ResNet-18** say which defects they see,
side by side: trained on whole bridge photos (**dacl10k**: crack, rust, spalling), on close-ups (**CODEBRIM**:
background, crack, spallation, efflorescence, exposed bars, corrosion stain) or on synthetic images.
Everything runs **inside the browser** (ONNX Runtime Web).
There is no server-side computation, the photo never leaves the computer, and no internet is needed.

## Start it (offline, on your laptop)

1. Double-click **`start_demo.bat`**. A black window opens and the browser shows the demo at <http://localhost:8000/>.
2. Keep the black window open while you use the demo. Close it to stop.

(Without the .bat file: `python serve.py` in this folder. Double-clicking `index.html` does **not** work,
because browsers do not allow a page opened from the disk to load the network files.)

Useful addresses:
- `http://localhost:8000/?example=6` opens example 6 directly (1–8, in the order shown on the page).
- `http://localhost:8000/?mode=codebrim` or `?mode=synthetic` starts in that tab (combine: `?mode=codebrim&example=5`).
- `http://localhost:8000/?camera` opens the live camera directly (combine: `?mode=codebrim&camera`; handy for a QR code in the slides).

## What it shows

| Tab | Networks | Output |
|---|---|---|
| Trained on bridge photos (dacl10k), default | ResNet-18 (ImageNet → synthetic → dacl10k, test mAP 0.746) and own CNN (synthetic → dacl10k, mAP 0.704) | a probability per label. A label is *detected* when it passes the threshold tuned on real_val (tick on the bar): ResNet 0.35 / 0.45 / 0.30, own CNN 0.25 / 0.35 / 0.30 for crack / rust / spalling |
| Trained on close-ups (CODEBRIM) | ResNet-18 (ImageNet → CODEBRIM, test mAP 0.943 on 632 patches) and own CNN (synthetic → CODEBRIM, mAP 0.906); for each network its best start in the project, all CODEBRIM training patches, seed 0 | a probability per label (6 labels). Thresholds tuned on the CODEBRIM validation patches: ResNet 0.95 / 0.60 / 0.85 / 0.05 / 0.55 / 0.25, own CNN 0.75 / 0.65 / 0.45 / 0.25 / 0.25 / 0.20 for background / crack / spallation / efflorescence / exposed bars / corrosion stain |
| Trained on synthetic images | ResNet-18 (synthetic test accuracy 0.866) and own CNN (0.853), trained only on synthetic images | one of pristine / crack / rust / spalling |

The 8 example photos (dacl10k and synthetic tabs) are dacl10k **test** photos, chosen by their annotated label with a
fixed random seed, **not** by whether the networks get them right. The page shows this expert label (the correct answer)
under the photo.

The CODEBRIM licence does not allow sharing its images, so the CODEBRIM tab has its own 8 **close-ups cut from dacl10k
test photos** (`examples/closeups/`, at most 500 px). They were picked by label and by how clearly the defect is visible
(candidates in a fixed random order, seed 0), without looking at any prediction. Their expert label comes from the
dacl10k annotation inside the crop: Crack / ACrack → crack, Spalling → spallation, Efflorescence → efflorescence,
ExposedRebars → exposed bars, Rust → corrosion stain, no damage at all → background (`examples/closeups.json` lists the
source photo and crop box of each). The CODEBRIM networks never saw these pictures, and dacl10k photos look different
from CODEBRIM patches, so some answers are wrong: that is honest and good for the discussion.

The photo is prepared exactly as in training: the whole photo is squeezed to 256 × 256 (bicubic, like Pillow),
then the centre 224 × 224 is taken.

### Live camera (added 7 Dec 2026)

**Live camera** next to *Upload photo* runs both networks of the chosen tab on the camera picture, again and again
(phones open the back camera; *Switch camera* appears when there is more than one).

- Every frame is prepared exactly like an uploaded photo: it is treated like a JPEG (drawn 2×, 4× or 8× smaller, still
  at least 256 px), squeezed to 256 × 256 (bicubic), then the centre 224 × 224 is taken. The **white frame** on the
  video marks this centre part (87.5 % of the width and height); the networks see nothing outside it.
- The bars and the verdict use the **mean of the last 5 frames**, so they do not jump with every small hand movement.
  The thresholds are the same as for photos. Switching the tab starts the mean again.
- Speed: both networks one after the other, about 5 frames per second on a laptop (headless Chrome, one thread).
  The read-out under the video shows the current rate.
- **Take photo** keeps the current frame (saved as JPEG) and analyses it like an uploaded photo, without the mean.
- The camera stops with *Stop camera*, when a photo or example is chosen, and when the browser tab is hidden.
  Nothing is recorded or sent anywhere; the frames are only analysed in the browser.
- Browsers allow the camera only on secure pages: the Netlify site (`https://`) and `http://localhost:8000/` both work.
  Opening the offline demo from another device in the network (`http://192.168.…`) does **not** give camera access.

### Second page: "Error measures" (`measures.html`, added 6 Dec 2026)

A page for the first question of the final talk (is cross-entropy the right measure?), linked from the top of the demo. Plots only, no explanatory text (serif headings, classic plot colours); the explanation is given in the talk.

1. **What does one wrong answer cost?** A slider sets how sure the network is of a wrong answer (50 % to 99.99 %).
   The plot and the table show the cost of this one answer in three measures: the error (always 1), the Brier score
   (2p², at most 2) and the cross-entropy (−ln(1 − p), no upper limit), and how many right answers given with 90 %
   confidence cost as much cross-entropy. Only the formulas, no network.
2. **Six measures over 150 epochs.** Error rate, balanced error, MCC, cross-entropy, Brier score and calibration error
   (ECE) of both networks after every training epoch, with an epoch slider and the best epoch of each measure. These
   are the saved validation measures of notebook 05 (3,129 synthetic validation images, trained with cross-entropy,
   seed 0), exported to `measures/history.json` by `scripts/export_measures_json.py` of the project; nothing is trained
   or computed again in the browser. Links can open a measure and epoch directly, e.g. `measures.html?measure=val_error&epoch=40`.

## Ideas for the class

- Click the examples. Some are right and some are wrong (for example, the "rust + spalling" photo gets "crack + spalling").
  That is honest and leads to the discussion of the scores.
- Switch to **Trained on synthetic images** and click a real photo. Networks trained only on synthetic images are often wrong
  on real photos: this is the domain gap.
- Open the **CODEBRIM** tab and click the close-ups, then upload a whole photo there: networks trained on close-ups
  expect a close-up.
- Upload a phone photo of a wall or bridge (or paste one with Ctrl + V).
- Open the page on a phone and use **Live camera** on a real wall: move closer and further away in the CODEBRIM tab
  (close-ups) and in the dacl10k tab (whole photos) and watch how the answers change.

## Checks that were done (22 Nov 2026)

- The ONNX files in Python on all 975 real test photos: ResNet-18 mAP 0.7460 and own CNN 0.7038, the same as in the model cards.
- Browser (Microsoft Edge) vs Python on the 8 examples, all 4 networks: **the same decision in 32 of 32 cases**
  (detected labels or top class). Probabilities differ by at most 0.05 for three networks, and by 0.32 for the
  synthetic own CNN on one real photo, with the same top class. The reason: Python reads JPEGs with Pillow's
  reduced-size decoding, while the browser decodes at full size and then shrinks.

## Checks for the CODEBRIM tab (6 Dec 2026)

- The two CODEBRIM ONNX files in Python on the 632 CODEBRIM test patches: ResNet-18 mAP 0.9425 and own CNN 0.9058,
  the same as the saved results to within 0.0003 (training measured in half precision on the GPU).
- Browser (Microsoft Edge, `?selftest`) vs Python, all 6 networks on all 16 example pictures (8 photos + 8 close-ups):
  **the same decision in 96 of 96 cases**. On the close-ups the probabilities agree to within 0.0004 (they are small
  enough that no reduced-size decoding happens); on the whole photos the differences are as described above.

## Checks for the live camera (7 Dec 2026)

- The photo preparation was moved into one function shared by photos and camera frames. `?selftest` before and after
  the change: all 6 networks on all 16 example pictures give **exactly the same probabilities** (largest difference 0).
- Headless Chrome with a fake camera streaming a close-up (1280 × 720): live mode, switching tabs while live,
  *Take photo* and *Stop camera* work without errors. Live, captured and uploaded versions of the same picture give the
  same decisions for both CODEBRIM networks (probabilities within 0.16; the video stream is compressed, the photo is not).

## Online (Netlify)

The folder is a plain static website (about 170 MB, the largest file 45 MB). It is hosted from the GitHub
repository <https://github.com/Bikalpa-gautam/SciML-Demo> with Netlify:

1. On netlify.com: **Add new site → Import an existing project → GitHub** → choose `SciML-Demo`.
2. Build settings: **leave the build command empty**, publish directory **`.`** (already set in `netlify.toml`). Deploy.
3. Every new push to `main` updates the site automatically.

`serve.py` and `start_demo.bat` are only needed offline; Netlify serves the files itself.
The supervisor agreed on 22 Nov 2026 to publish the demo with the trained networks.

## Licences

- **Code** (`index.html`, `style.css`, `app.js`, `serve.py`, `start_demo.bat`): MIT (see `LICENSE`).
- **Example photos** (`examples/`): from dacl10k (Flotzinger et al., WACV 2024), licence **CC BY-NC 4.0**: credit the authors, non-commercial use only. The close-ups in `examples/closeups/` are crops of dacl10k photos (changed: cropped and resized), same licence. Not covered by the MIT licence.
- **Networks** (`models/`): trained by Bikalpa Gautam on the ETH course's synthetic images and on dacl10k photos; published with the supervisor's agreement for non-commercial teaching and research use.
- **CODEBRIM networks** (`models/codebrim_*.onnx`): trained on the CODEBRIM dataset. Its licence allows sharing trained models that contain none of the data, under the same terms: **non-commercial research and educational use only**. No CODEBRIM image is included. Reference: M. Mundt, S. Majumder, S. Murali, P. Panetsos, V. Ramesh, "Meta-learning Convolutional Neural Architectures for Multi-target Concrete Defect Classification with the COncrete DEfect BRidge IMage Dataset", CVPR 2019.
- **ONNX Runtime Web** (`ort/`): MIT licence, © Microsoft Corporation.

## Files

| File | What it is |
|---|---|
| `index.html`, `style.css`, `app.js` | the page (plain HTML / CSS / JavaScript, no build step), including the live camera |
| `measures.html`, `measures.js`, `measures/history.json` | the second page, "Error measures" (six measures per epoch, cost of one wrong answer) |
| `models/*.onnx` | the 6 networks: 4 copied from `presentation/models/` (exported 25 Oct 2026), 2 CODEBRIM networks from `submission/models/codebrim_*` (exported 6 Dec 2026 by `scripts/export_codebrim_onnx.py`) |
| `ort/` | ONNX Runtime Web 1.20.1 (MIT licence, Microsoft), the engine that runs `.onnx` files in the browser |
| `examples/` | 8 dacl10k test photos (resized to at most 1280 px) and `examples.json` with their annotations |
| `examples/closeups/` | 8 close-ups cut from dacl10k test photos for the CODEBRIM tab, and `examples/closeups.json` (source photo, crop box, expert label) |
| `serve.py`, `start_demo.bat` | the small local web server for offline use |
| `netlify.toml` | Netlify settings (no build step, correct file types for `.wasm` / `.mjs`) |
