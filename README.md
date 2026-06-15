Leaf Detector App

Simple Tkinter GUI that uses ORB descriptors and a precomputed index (`leaf_index.npz`) to predict the leaf type.

Usage:
1. Create/activate the project's Python environment (the workspace has a venv configured).
2. Install dependencies:

```bash
pip install -r leaf_detector_app/requirements.txt
```

3. Run the GUI:

```bash
python leaf_detector_app/app.py
```

Notes:
- The app expects `leaf_index.npz` in the workspace root (one level above the app folder).
- If you want, I can run a quick test classification on sample images from `data_leaf`.
Additional features:
- Drag-and-drop: optional. Install `tkinterdnd2` for native drag-and-drop support.
- Batch save: use `Save Batch Results` to export CSV with predictions for loaded images.
- Webcam streaming: `Start Stream` runs real-time detection.
- Build EXE: run `build_exe.bat` (Windows) after installing `pyinstaller`.

Build instructions (Windows):

```powershell
cd leaf_detector_app
pip install -r requirements.txt
pyinstaller --onefile --noconsole app.py
```

If you want, saya bisa run beberapa tes otomatis di repo (non-GUI) untuk verifikasi.
