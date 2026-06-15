import os
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog
from PIL import Image, ImageTk
import cv2
import numpy as np
import csv

try:
    # optional drag-and-drop support
    from tkinterdnd2 import DND_FILES, TkinterDnD
    DND_AVAILABLE = True
except Exception:
    DND_AVAILABLE = False

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(ROOT_DIR, '..', 'leaf_index.npz')


class LeafDetector:
    def __init__(self, model_path=MODEL_PATH):
        self.model = np.load(model_path, allow_pickle=True)
        # build index: stack descriptors and labels
        descs = []
        labels = []
        for name in self.model.files:
            arr = self.model[name].astype(np.uint8)
            descs.append(arr)
            labels += [name] * arr.shape[0]
        self._descs = np.vstack(descs)
        self._labels = np.array(labels)
        self.orb = cv2.ORB_create(nfeatures=800)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    def image_descriptors(self, img_bgr):
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        kps, descs = self.orb.detectAndCompute(gray, None)
        return kps, descs

    def predict(self, img_bgr, ratio_test=0.75):
        kps, descs = self.image_descriptors(img_bgr)
        if descs is None or len(descs) == 0:
            return None, None, 0

        # knnMatch each descriptor to the index and apply ratio test
        # Note: knnMatch can be expensive for large index but acceptable for small datasets
        matches = self.matcher.knnMatch(descs, self._descs, k=2)
        votes = {}
        distances = {}
        good = 0
        for m_n in matches:
            if len(m_n) < 2:
                continue
            m, n = m_n
            if m.distance < ratio_test * n.distance:
                lbl = self._labels[m.trainIdx]
                votes[lbl] = votes.get(lbl, 0) + 1
                distances.setdefault(lbl, []).append(m.distance)
                good += 1

        if good == 0:
            # fallback: use raw matches without ratio test
            raw_matches = self.matcher.match(descs, self._descs)
            for m in raw_matches:
                lbl = self._labels[m.trainIdx]
                votes[lbl] = votes.get(lbl, 0) + 1
                distances.setdefault(lbl, []).append(m.distance)
            good = len(raw_matches)

        # choose label with most votes
        best_label = max(votes.items(), key=lambda x: x[1])[0]
        mean_dist = float(np.mean(distances[best_label])) if distances.get(best_label) else float('inf')
        confidence = 100.0 * (votes[best_label] / float(len(descs)))
        return best_label, mean_dist, confidence


class App(tk.Tk if not DND_AVAILABLE else TkinterDnD.Tk):
    def __init__(self):
        super().__init__()
        self.title('Leaf Detector')
        self.geometry('1000x640')
        self.detector = LeafDetector()

        # Top buttons
        self.btn_frame = tk.Frame(self)
        self.btn_frame.pack(side='top', fill='x', pady=6)

        self.open_btn = tk.Button(self.btn_frame, text='Open Image(s)', command=self.open_images)
        self.open_btn.pack(side='left', padx=6)

        self.folder_btn = tk.Button(self.btn_frame, text='Open Folder', command=self.open_folder)
        self.folder_btn.pack(side='left', padx=6)

        self.save_btn = tk.Button(self.btn_frame, text='Save Batch Results', command=self.save_batch_results)
        self.save_btn.pack(side='left', padx=6)

        self.cam_btn = tk.Button(self.btn_frame, text='Start Stream', command=self.toggle_stream)
        self.cam_btn.pack(side='left', padx=6)

        self.run_btn = tk.Button(self.btn_frame, text='Detect Leaf', command=self.run_detection)
        self.run_btn.pack(side='left', padx=6)
        
        self.enroll_btn = tk.Button(self.btn_frame, text='Enroll Image', command=self.enroll_image)
        self.enroll_btn.pack(side='left', padx=6)

        self.info_label = tk.Label(self.btn_frame, text='No image loaded')
        self.info_label.pack(side='left', padx=12)

        # Main content: left thumbnail panel, right canvas preview
        self.main_frame = tk.Frame(self)
        self.main_frame.pack(expand=True, fill='both')

        self.left_panel = tk.Frame(self.main_frame, width=200)
        self.left_panel.pack(side='left', fill='y')

        self.thumb_listbox = tk.Listbox(self.left_panel, width=30, height=30)
        self.thumb_listbox.pack(side='left', fill='y', padx=(6,0), pady=6)
        self.thumb_listbox.bind('<<ListboxSelect>>', self.on_select)

        self.scrollbar = tk.Scrollbar(self.left_panel, orient='vertical')
        self.scrollbar.config(command=self.thumb_listbox.yview)
        self.scrollbar.pack(side='right', fill='y')
        self.thumb_listbox.config(yscrollcommand=self.scrollbar.set)

        self.canvas = tk.Canvas(self.main_frame, bg='gray')
        self.canvas.pack(side='right', expand=True, fill='both')

        # drag and drop (optional)
        if DND_AVAILABLE:
            self.thumb_listbox.drop_target_register(DND_FILES)
            self.thumb_listbox.dnd_bind('<<Drop>>', self._on_drop)

        # State
        self.image_paths = []
        self.thumb_images = []
        self.current_image = None
        self.current_image_bgr = None
        self.streaming = False
        self.cap = None

    def _on_drop(self, event):
        # event.data may contain a space-separated list of file paths
        data = event.data
        if data:
            files = self.tk.splitlist(data)
            imgs = [f for f in files if os.path.splitext(f)[1].lower() in ('.png', '.jpg', '.jpeg', '.bmp')]
            if imgs:
                self.load_paths(imgs)

    def open_images(self):
        paths = filedialog.askopenfilenames(filetypes=[('Image files', '*.png;*.jpg;*.jpeg;*.bmp')])
        if not paths:
            return
        self.load_paths(list(paths))

    def open_folder(self):
        folder = filedialog.askdirectory()
        if not folder:
            return
        exts = ('.png', '.jpg', '.jpeg', '.bmp')
        paths = [os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(exts)]
        paths.sort()
        if not paths:
            messagebox.showinfo('No images', 'No images found in folder')
            return
        self.load_paths(paths)

    def load_paths(self, paths):
        self.image_paths = paths
        self.thumb_images.clear()
        self.thumb_listbox.delete(0, tk.END)
        for p in paths:
            try:
                img = Image.open(p).convert('RGB')
                resample = getattr(Image, 'Resampling', Image).LANCZOS
                thumb = img.copy()
                thumb.thumbnail((120, 90), resample)
                tkthumb = ImageTk.PhotoImage(thumb)
                self.thumb_images.append(tkthumb)
                self.thumb_listbox.insert(tk.END, os.path.basename(p))
            except Exception:
                self.thumb_images.append(None)
                self.thumb_listbox.insert(tk.END, os.path.basename(p) + ' (err)')
        # select first
        if len(paths) > 0:
            self.thumb_listbox.select_set(0)
            self.show_image_at_index(0)

    def on_select(self, evt):
        sel = evt.widget.curselection()
        if not sel:
            return
        idx = sel[0]
        self.show_image_at_index(idx)

    def show_image_at_index(self, idx):
        path = self.image_paths[idx]
        try:
            img = Image.open(path)
            resample = getattr(Image, 'Resampling', Image).LANCZOS
            display = img.copy()
            display.thumbnail((800, 600), resample)
            self.current_image = ImageTk.PhotoImage(display)
            self.canvas.delete('all')
            self.canvas.create_image(10, 10, anchor='nw', image=self.current_image)
            self.info_label.config(text=os.path.basename(path))
            bgr = cv2.cvtColor(np.array(img.convert('RGB'))[:, :, ::-1], cv2.COLOR_RGB2BGR)
            self.current_image_bgr = bgr
        except Exception as e:
            messagebox.showerror('Error', f'Failed to open image:\n{e}')

    def toggle_stream(self):
        if not self.streaming:
            self.start_stream()
            self.cam_btn.config(text='Stop Stream')
        else:
            self.stop_stream()
            self.cam_btn.config(text='Start Stream')

    def start_stream(self):
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror('Webcam', 'Cannot open webcam')
            return
        self.streaming = True
        self._stream_loop()

    def stop_stream(self):
        self.streaming = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def _stream_loop(self):
        if not self.streaming or self.cap is None:
            return
        ret, frame = self.cap.read()
        if ret:
            # run detection on resized frame for speed
            small = cv2.resize(frame, (320, 240))
            label, dist, conf = self.detector.predict(small)
            display = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(display)
            resample = getattr(Image, 'Resampling', Image).LANCZOS
            display_img = img.copy()
            display_img.thumbnail((800, 600), resample)
            self.current_image = ImageTk.PhotoImage(display_img)
            self.canvas.delete('all')
            self.canvas.create_image(10, 10, anchor='nw', image=self.current_image)
            if label is not None:
                self.canvas.create_text(20, 20, anchor='nw', text=f'{label} ({conf:.0f}%)', fill='yellow', font=('Arial', 16, 'bold'))
        self.after(80, self._stream_loop)

    def use_webcam(self):
        # legacy single capture
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            messagebox.showerror('Webcam', 'Cannot open webcam')
            return
        ret, frame = cap.read()
        cap.release()
        if not ret:
            messagebox.showerror('Webcam', 'Failed to capture frame')
            return
        # show captured frame
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        resample = getattr(Image, 'Resampling', Image).LANCZOS
        display = img.copy()
        display.thumbnail((800, 600), resample)
        self.current_image = ImageTk.PhotoImage(display)
        self.canvas.delete('all')
        self.canvas.create_image(10, 10, anchor='nw', image=self.current_image)
        self.info_label.config(text='Webcam capture')
        self.current_image_bgr = frame

    def run_detection(self):
        if self.current_image_bgr is None:
            messagebox.showwarning('No image', 'Please open or capture an image first')
            return
        label, dist, conf = self.detector.predict(self.current_image_bgr)
        if label is None:
            messagebox.showinfo('Result', 'No features detected in image. Try a clearer photo.')
            return
        messagebox.showinfo('Result', f'Predicted: {label}\nDistance: {dist:.1f}\nConfidence: {conf:.1f}%')

    def enroll_image(self):
        if self.current_image_bgr is None:
            messagebox.showwarning('No image', 'Please open or capture an image first')
            return
        # ask for label
        label = tk.simpledialog.askstring('Enroll', 'Enter label/class name for this image:')
        if not label:
            return
        # extract descriptors
        kps, descs = self.detector.image_descriptors(self.current_image_bgr)
        if descs is None or len(descs) == 0:
            messagebox.showerror('Enroll', 'No descriptors found in image; choose a clearer image.')
            return
        # load existing npz
        npz_path = os.path.join(ROOT_DIR, '..', 'leaf_index.npz')
        npz_path = os.path.normpath(npz_path)
        data = dict(np.load(npz_path, allow_pickle=True))
        # ensure dtype uint8
        new_descs = descs.astype(np.uint8)
        if label in data:
            data[label] = np.vstack([data[label], new_descs])
        else:
            data[label] = new_descs
        # write back (overwrite)
        np.savez(npz_path, **data)
        # update in-memory detector index
        self.detector = LeafDetector(model_path=npz_path)
        messagebox.showinfo('Enroll', f'Enrolled {len(new_descs)} descriptors to class "{label}"')

    def save_batch_results(self):
        if not self.image_paths:
            messagebox.showwarning('No images', 'No images loaded to save results')
            return
        out_path = filedialog.asksaveasfilename(defaultextension='.csv', filetypes=[('CSV files','*.csv')])
        if not out_path:
            return
        rows = []
        for p in self.image_paths:
            try:
                img = cv2.imread(p)
                label, dist, conf = self.detector.predict(img)
                rows.append((os.path.basename(p), label or '', dist if dist is not None else '', conf))
            except Exception as e:
                rows.append((os.path.basename(p), 'ERROR', '', 0))

        with open(out_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['filename','label','distance','confidence'])
            writer.writerows(rows)

        messagebox.showinfo('Saved', f'Batch results saved to {out_path}')


if __name__ == '__main__':
    app = App()
    app.mainloop()
