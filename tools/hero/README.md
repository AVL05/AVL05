# Profile hero generator

This tool turns a local portrait into the two WebP images used by the profile README. The first run downloads the model weights. Both models run on your computer and the input photo stays at its original path.

## Run on Windows

From the repository root, with 64-bit Python 3.12 installed:

~~~powershell
$heroEnv = Join-Path $env:LOCALAPPDATA 'AVL05\hero-venv'
py -3.12 -m venv $heroEnv
& "$heroEnv\Scripts\python.exe" -m pip install -r tools/hero/requirements.txt
& "$heroEnv\Scripts\python.exe" tools/hero/generate.py 'C:\path\to\portrait.jpg'
~~~

Choose a photo with one clearly visible face and some room around the head. The script writes `assets/hero.webp` and `assets/hero-static.webp` by default. Use `--output` to preview a new render in another folder. Models are cached in `%LOCALAPPDATA%\AVL05\hero-models`. Use `--cache` to choose a different directory outside the repository. Windows uses its installed Arial fonts. On other platforms with compatible wheels, provide local font files with `--bold-font` and `--regular-font`.

## How it works

1. Pillow reads the photo and applies its EXIF orientation so the image and landmark coordinates have the same reference frame.
2. MediaPipe Face Landmarker estimates landmark positions from the photo. The script expects one face and uses the landmark bounds to position it in the composition. The rembg IS-Net segmentation model estimates a foreground mask. The script uses that mask as the alpha channel, preserving the colors from the source photo.
3. Pillow composes the portrait and typography on a 1200 × 630 canvas. For the particle sequence it samples positions and RGB colors from the cutout. A fixed random seed assigns each particle a path, and eased motion brings the particles back to their starting positions.
4. The scanner reveals the detected landmarks and MediaPipe's face mesh connections from top to bottom. After the mesh fades, the underline highlights each review step. Both ends of the eight-second loop use the same resting composition.
5. Pillow encodes a looping WebP and a still from the same first frame. The encoder tries smaller quality settings if needed to stay below 5 MB. It writes fresh images without EXIF, XMP or ICC metadata from the input.

In an interview, you can describe the two models as measuring different things. Segmentation estimates which pixels belong to the subject. Face Landmarker estimates facial geometry. The animation uses those outputs and the photo's existing pixels to drive ordinary image compositing.

## Licenses and credits

| Component | License or terms |
| --- | --- |
| [rembg](https://github.com/danielgatis/rembg) | MIT |
| [IS-Net / DIS](https://github.com/xuebinqin/DIS) | Apache 2.0 for the upstream code and evaluation metric. The upstream project distributes the general-use weights separately and does not give them a separate explicit license. |
| [MediaPipe](https://github.com/google-ai-edge/mediapipe) and [Face Landmarker model](https://huggingface.co/litert-community/MediaPipe-FaceLandmarker) | Apache 2.0 |
| [Pillow](https://github.com/python-pillow/Pillow) and [NumPy](https://github.com/numpy/numpy) | HPND and BSD 3-Clause, respectively |
| [Arial](https://learn.microsoft.com/en-us/typography/font-list/arial) | System font, subject to its installed license |

The repository contains the rendered images and source code. The model files, font files, virtual environment and original portrait stay local.
