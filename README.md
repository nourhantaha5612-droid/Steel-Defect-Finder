# Steel Defect Finder (runs fully in the browser)

Static website: `index.html` + `engine.js` + `model/`. No server, no Python at runtime.
Images never leave the user's device.

## 1) Create the `model/` folder (once)
```
pip install tensorflow tensorflowjs numpy opencv-python
python export_to_tfjs.py --model member4_outputs/mobilenetv2_steel_defect.keras \
                         --unet  member5_outputs/unet_steel_defect.keras --out model --test strip.jpg
```
(`--unet` is optional. Add `--quantize` to halve the file size.)

## 2) Publish on GitHub Pages
Upload to a repo: `index.html`, `engine.js`, `.nojekyll`, and the whole `model/` folder.
Settings -> Pages -> Branch `main`, folder `/ (root)`.

## Test locally
`python -m http.server 8000` then open http://localhost:8000  (opening index.html by double-click will not work).
