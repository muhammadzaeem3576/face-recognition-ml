"""FaceRecog AI - professional desktop GUI.

Face Recognition using Supervised Machine Learning
AIC354 Machine Learning Fundamentals
Muhammad Zaeem (SP25-BDS-030)
Instructor: Ms. Naima Javed
COMSATS University Islamabad

Run:
    pip install -r requirements.txt
    python train_models.py        # benchmark results (first time)
    python app.py

Live registration: Register Face -> enter name -> Start Registration ->
slowly move your face left/right/up/down.  The app auto-captures about 50
face crops.  Then Train Model -> Train Registered Model.  After that, Live
Recognition can recognise the registered person by name.
Registered face images are stored only on this computer.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import threading
from pathlib import Path
from tkinter import messagebox

import cv2
from PIL import Image

try:
    import customtkinter as ctk
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "CustomTkinter is not installed. Run: pip install -r requirements.txt"
    ) from exc

from face_utils import (
    MODEL_PATH,
    REGISTERED_DIR,
    detect_largest_face,
    get_face_cascade,
    load_registered_dataset,
    predict_registered_face,
    safe_person_name,
    train_registered_model,
)

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
TARGET_CAPTURES = 50

# Design A: professional modern dark theme.
BG = "#0A1120"
SIDEBAR = "#0D1628"
PANEL = "#111C2F"
PANEL_2 = "#16233A"
BORDER = "#22314D"
TEXT = "#E8EEF8"
MUTED = "#94A3B8"
TEAL = "#14B8A6"
TEAL_LIGHT = "#2DD4BF"
DARK_ON_TEAL = "#03211C"
RED = "#F87171"
AMBER = "#FBBF24"

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("green")


def load_summary() -> dict:
    path = RESULTS_DIR / "summary.json"
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def load_result_rows(filename: str) -> list[dict]:
    path = RESULTS_DIR / filename
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


class FaceRecogApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("FaceRecog AI | Face Recognition using Supervised Machine Learning")
        self.geometry("1280x820")
        self.minsize(1120, 720)
        self.configure(fg_color=BG)

        self.summary = load_summary()
        self.olivetti = self.summary.get("olivetti", {})
        self.lfw = self.summary.get("lfw", {})
        self.camera = None
        self.camera_mode = None  # None, "register", "recognize"
        self.frame_count = 0
        self.capture_count = 0
        self.capture_name = ""
        self.cascade = None
        self.camera_error = ""
        self.current_page = ""
        self.nav_buttons = {}
        self.pages = {}
        self._photo_refs = []

        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        self._build_sidebar()
        self._build_pages()
        self.show_page("Dashboard")
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.after(40, self._camera_loop)

    # ------------------------------------------------------------------ UI
    def _build_sidebar(self):
        sidebar = ctk.CTkFrame(self, width=224, corner_radius=0, fg_color=SIDEBAR)
        sidebar.grid(row=0, column=0, sticky="nsew")
        sidebar.grid_propagate(False)

        logo_row = ctk.CTkFrame(sidebar, fg_color="transparent")
        logo_row.pack(fill="x", padx=18, pady=(20, 8))
        logo = ctk.CTkLabel(
            logo_row, text="FR", width=42, height=42, corner_radius=12,
            fg_color=TEAL, text_color="white",
            font=ctk.CTkFont(size=17, weight="bold"),
        )
        logo.pack(side="left")
        title_box = ctk.CTkFrame(logo_row, fg_color="transparent")
        title_box.pack(side="left", padx=(10, 0))
        ctk.CTkLabel(
            title_box, text="FaceRecog AI", text_color=TEXT,
            font=ctk.CTkFont(size=17, weight="bold"),
        ).pack(anchor="w")
        ctk.CTkLabel(
            title_box, text="Supervised ML System", text_color=MUTED,
            font=ctk.CTkFont(size=11),
        ).pack(anchor="w")

        nav = [
            ("Dashboard", "⌂"),
            ("Register Face", "+"),
            ("Saved Faces", "▣"),
            ("Train Model", "◎"),
            ("Live Recognition", "◉"),
            ("Compare Models", "▦"),
            ("Dataset", "▤"),
            ("About Project", "ⓘ"),
        ]
        for name, icon in nav:
            button = ctk.CTkButton(
                sidebar, text=f"{icon}   {name}", anchor="w", height=40,
                corner_radius=10, fg_color="transparent", hover_color=PANEL_2,
                text_color=MUTED, font=ctk.CTkFont(size=13),
                command=lambda page=name: self.show_page(page),
            )
            button.pack(fill="x", padx=14, pady=3)
            self.nav_buttons[name] = button

        best = self.olivetti.get("best_model_by_validation", "Run training")
        metrics = self.olivetti.get("best_model_test_metrics", {})
        accuracy = metrics.get("accuracy")
        accuracy_text = f"{accuracy * 100:.1f}%" if isinstance(accuracy, (int, float)) else "--"
        card = ctk.CTkFrame(sidebar, fg_color=PANEL, corner_radius=14, border_width=1, border_color=BORDER)
        card.pack(fill="x", padx=14, pady=(24, 10))
        ctk.CTkLabel(card, text="SELECTED MODEL", text_color=MUTED, font=ctk.CTkFont(size=10, weight="bold")).pack(anchor="w", padx=13, pady=(12, 2))
        ctk.CTkLabel(card, text=str(best), text_color=TEXT, font=ctk.CTkFont(size=14, weight="bold"), wraplength=165, justify="left").pack(anchor="w", padx=13)
        ctk.CTkLabel(card, text=accuracy_text, text_color=TEAL_LIGHT, font=ctk.CTkFont(size=24, weight="bold")).pack(anchor="w", padx=13)
        ctk.CTkLabel(card, text="Olivetti test accuracy", text_color=MUTED, font=ctk.CTkFont(size=11)).pack(anchor="w", padx=13, pady=(0, 12))

        ctk.CTkLabel(
            sidebar,
            text="AIC354\nMachine Learning\nFundamentals\n\nMuhammad Zaeem\nSP25-BDS-030",
            text_color=MUTED, font=ctk.CTkFont(size=11), justify="left",
        ).pack(anchor="w", padx=18, pady=(16, 18), side="bottom")

    def _page_frame(self, name: str):
        frame = ctk.CTkFrame(self, fg_color=BG, corner_radius=0)
        frame.grid(row=0, column=1, sticky="nsew", padx=22, pady=20)
        self.pages[name] = frame
        return frame

    def _heading(self, parent, title: str, subtitle: str, badge: str | None = None):
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", pady=(0, 16))
        box = ctk.CTkFrame(row, fg_color="transparent")
        box.pack(side="left", fill="x", expand=True)
        ctk.CTkLabel(box, text=title, text_color=TEXT, font=ctk.CTkFont(size=25, weight="bold")).pack(anchor="w")
        ctk.CTkLabel(box, text=subtitle, text_color=MUTED, font=ctk.CTkFont(size=13)).pack(anchor="w", pady=(3, 0))
        if badge:
            ctk.CTkLabel(
                row, text=badge, text_color=TEAL_LIGHT, fg_color="#123B36",
                corner_radius=999, padx=12, pady=6,
                font=ctk.CTkFont(size=11, weight="bold"),
            ).pack(side="right", anchor="n")
        return row

    def _card(self, parent, **kwargs):
        return ctk.CTkFrame(
            parent, fg_color=PANEL, corner_radius=16,
            border_width=1, border_color=BORDER, **kwargs,
        )

    def _primary_button(self, parent, text, command, **kwargs):
        return ctk.CTkButton(
            parent, text=text, command=command, height=42, corner_radius=11,
            fg_color=TEAL, hover_color=TEAL_LIGHT, text_color=DARK_ON_TEAL,
            font=ctk.CTkFont(size=13, weight="bold"), **kwargs,
        )

    def _secondary_button(self, parent, text, command, **kwargs):
        return ctk.CTkButton(
            parent, text=text, command=command, height=42, corner_radius=11,
            fg_color=PANEL_2, hover_color="#1E2F4D", text_color=TEXT,
            border_width=1, border_color=BORDER,
            font=ctk.CTkFont(size=13, weight="bold"), **kwargs,
        )

    def _stat_card(self, parent, label, value, note=""):
        card = self._card(parent)
        ctk.CTkLabel(card, text=label.upper(), text_color=MUTED, font=ctk.CTkFont(size=10, weight="bold")).pack(anchor="w", padx=14, pady=(12, 2))
        ctk.CTkLabel(card, text=str(value), text_color=TEXT, font=ctk.CTkFont(size=23, weight="bold")).pack(anchor="w", padx=14)
        if note:
            ctk.CTkLabel(card, text=note, text_color=MUTED, font=ctk.CTkFont(size=11)).pack(anchor="w", padx=14, pady=(0, 12))
        else:
            ctk.CTkLabel(card, text="", font=ctk.CTkFont(size=5)).pack(pady=(0, 7))
        return card

    def _image_label(self, parent, image_path: Path, size=(520, 300), text="Image not available yet.\nRun: python train_models.py"):
        if image_path.exists():
            image = Image.open(image_path).convert("RGB")
            photo = ctk.CTkImage(light_image=image, dark_image=image, size=size)
            self._photo_refs.append(photo)
            return ctk.CTkLabel(parent, image=photo, text="")
        return ctk.CTkLabel(parent, text=text, text_color=MUTED, font=ctk.CTkFont(size=13), justify="center")

    # ---------------------------------------------------------------- pages
    def _build_pages(self):
        self._build_dashboard()
        self._build_register()
        self._build_saved_faces()
        self._build_train()
        self._build_recognize()
        self._build_compare()
        self._build_dataset()
        self._build_about()

    def _build_dashboard(self):
        page = self._page_frame("Dashboard")
        self._heading(
            page, "Face Recognition Dashboard",
            "Register once from camera · Train · Recognize by name in real time",
            "●  SYSTEM READY",
        )
        metrics = self.olivetti.get("best_model_test_metrics", {})
        accuracy = metrics.get("accuracy")
        stats = ctk.CTkFrame(page, fg_color="transparent")
        stats.pack(fill="x")
        for i in range(4):
            stats.grid_columnconfigure(i, weight=1)
        cards = [
            self._stat_card(stats, "Dataset people", self.olivetti.get("people", 40), "Olivetti Faces"),
            self._stat_card(stats, "Face images", self.olivetti.get("images", 400), "10 images per person"),
            self._stat_card(stats, "Models compared", 7, "Supervised classifiers"),
            self._stat_card(
                stats, "Selected model accuracy",
                f"{accuracy * 100:.1f}%" if isinstance(accuracy, (int, float)) else "--",
                str(self.olivetti.get("best_model_by_validation", "Run training first")),
            ),
        ]
        for i, card in enumerate(cards):
            card.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 6, 0 if i == 3 else 6))

        middle = ctk.CTkFrame(page, fg_color="transparent")
        middle.pack(fill="both", expand=True, pady=(16, 0))
        middle.grid_columnconfigure(0, weight=3)
        middle.grid_columnconfigure(1, weight=2)
        middle.grid_rowconfigure(0, weight=1)

        chart_card = self._card(middle)
        chart_card.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        ctk.CTkLabel(chart_card, text="Model Comparison — Olivetti Test Set", text_color=TEXT, font=ctk.CTkFont(size=16, weight="bold")).pack(anchor="w", padx=16, pady=(14, 6))
        self._image_label(chart_card, RESULTS_DIR / "model_comparison.png", size=(590, 350)).pack(padx=12, pady=(0, 12), expand=True)

        action_card = self._card(middle)
        action_card.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        ctk.CTkLabel(action_card, text="Quick Start", text_color=TEXT, font=ctk.CTkFont(size=16, weight="bold")).pack(anchor="w", padx=16, pady=(14, 4))
        ctk.CTkLabel(
            action_card,
            text="1. Register your face from camera\n2. Train the registered model\n3. Open Live Recognition\n4. Show your face — name appears",
            text_color=MUTED, font=ctk.CTkFont(size=13), justify="left",
        ).pack(anchor="w", padx=16, pady=(4, 14))
        self._primary_button(action_card, "Register My Face", lambda: self.show_page("Register Face")).pack(fill="x", padx=16, pady=5)
        self._secondary_button(action_card, "Train Registered Model", lambda: self.show_page("Train Model")).pack(fill="x", padx=16, pady=5)
        self._secondary_button(action_card, "Start Live Recognition", lambda: self.show_page("Live Recognition")).pack(fill="x", padx=16, pady=5)
        self.dashboard_status = ctk.CTkLabel(action_card, text=self._registered_status_text(), text_color=TEAL_LIGHT, font=ctk.CTkFont(size=12), justify="left", wraplength=300)
        self.dashboard_status.pack(anchor="w", padx=16, pady=(14, 14))

    def _build_register(self):
        page = self._page_frame("Register Face")
        self._heading(
            page, "Register Face",
            "Show your face to the camera and move slowly at different angles. No photo upload needed.",
            "AUTO-CAPTURE",
        )
        body = ctk.CTkFrame(page, fg_color="transparent")
        body.pack(fill="both", expand=True)
        body.grid_columnconfigure(0, weight=3)
        body.grid_columnconfigure(1, weight=2)
        body.grid_rowconfigure(0, weight=1)

        camera_card = self._card(body)
        camera_card.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        self.register_camera_label = ctk.CTkLabel(
            camera_card,
            text="Camera preview will appear here.\n\nEnter your name, then press Start Registration.",
            text_color=MUTED, font=ctk.CTkFont(size=15), justify="center", wraplength=430,
        )
        self.register_camera_label.pack(fill="both", expand=True, padx=14, pady=14)

        panel = self._card(body)
        panel.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        ctk.CTkLabel(panel, text="Person Name", text_color=TEXT, font=ctk.CTkFont(size=14, weight="bold")).pack(anchor="w", padx=16, pady=(16, 6))
        self.register_name = ctk.CTkEntry(
            panel, height=44, corner_radius=11, fg_color=BG, border_color=BORDER,
            text_color=TEXT, placeholder_text="e.g. Muhammad Zaeem",
            font=ctk.CTkFont(size=14),
        )
        self.register_name.pack(fill="x", padx=16)
        self.register_name.insert(0, "Muhammad Zaeem")
        ctk.CTkLabel(
            panel,
            text="Move your face slowly:\nstraight · left · right · up · down · normal smile\n\nKeep good light and stay inside the camera view. The app saves only cropped face images on this computer, with your consent.",
            text_color=MUTED, font=ctk.CTkFont(size=13), justify="left", wraplength=340,
        ).pack(anchor="w", padx=16, pady=(14, 12))
        self.capture_progress = ctk.CTkProgressBar(panel, height=12, corner_radius=99, fg_color=PANEL_2, progress_color=TEAL)
        self.capture_progress.set(0)
        self.capture_progress.pack(fill="x", padx=16)
        self.capture_status = ctk.CTkLabel(
            panel, text=f"Captured 0 / {TARGET_CAPTURES}", text_color=TEAL_LIGHT,
            font=ctk.CTkFont(size=13, weight="bold"), justify="left", wraplength=340,
        )
        self.capture_status.pack(anchor="w", padx=16, pady=(8, 12))
        self._primary_button(panel, "Start Registration", self.start_registration).pack(fill="x", padx=16, pady=5)
        self._secondary_button(panel, "Stop Camera", self.stop_camera).pack(fill="x", padx=16, pady=5)
        # These appear below Stop Camera only after registration is complete
        # (or when registered faces already exist), so the user does not need
        # to leave this page to train.
        self.register_train_button = self._primary_button(
            panel, "Train Registered Model", self.train_from_register
        )
        self.register_recognize_button = self._secondary_button(
            panel, "Go to Live Recognition", lambda: self.show_page("Live Recognition")
        )
        self.registered_users_label = ctk.CTkLabel(panel, text=self._registered_status_text(), text_color=MUTED, font=ctk.CTkFont(size=12), justify="left", wraplength=320)
        self.registered_users_label.pack(anchor="w", padx=16, pady=(14, 16))

    def _build_saved_faces(self):
        page = self._page_frame("Saved Faces")
        self._heading(
            page, "Saved Faces",
            "Faces saved from camera registration. Select a person, then delete if needed.",
            "LOCAL STORAGE",
        )
        body = ctk.CTkFrame(page, fg_color="transparent")
        body.pack(fill="both", expand=True)
        body.grid_columnconfigure(0, weight=3)
        body.grid_columnconfigure(1, weight=2)
        body.grid_rowconfigure(0, weight=1)

        list_card = self._card(body)
        list_card.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        ctk.CTkLabel(
            list_card, text="Registered People", text_color=TEXT,
            font=ctk.CTkFont(size=16, weight="bold"),
        ).pack(anchor="w", padx=18, pady=(18, 4))
        ctk.CTkLabel(
            list_card,
            text="Select one person from the list.",
            text_color=MUTED, font=ctk.CTkFont(size=12),
        ).pack(anchor="w", padx=18, pady=(0, 12))
        self.saved_face_var = ctk.StringVar(value="")
        self.saved_faces_list = ctk.CTkScrollableFrame(
            list_card, fg_color="transparent",
            scrollbar_button_color=PANEL_2, scrollbar_button_hover_color=BORDER,
        )
        self.saved_faces_list.pack(fill="both", expand=True, padx=14, pady=(0, 14))

        panel = self._card(body)
        panel.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        ctk.CTkLabel(
            panel, text="Selected Person", text_color=TEXT,
            font=ctk.CTkFont(size=16, weight="bold"),
        ).pack(anchor="w", padx=18, pady=(18, 8))
        self.saved_selected_label = ctk.CTkLabel(
            panel, text="No person selected.", text_color=TEAL_LIGHT,
            font=ctk.CTkFont(size=15, weight="bold"),
            justify="left", wraplength=320,
        )
        self.saved_selected_label.pack(anchor="w", padx=18)
        self.saved_faces_status = ctk.CTkLabel(
            panel, text=self._registered_status_text(), text_color=MUTED,
            font=ctk.CTkFont(size=12), justify="left", wraplength=320,
        )
        self.saved_faces_status.pack(anchor="w", padx=18, pady=(12, 16))
        self._secondary_button(
            panel, "Refresh List", self.refresh_saved_faces
        ).pack(fill="x", padx=16, pady=5)
        self._primary_button(
            panel, "Train Registered Model", self.train_from_saved_faces
        ).pack(fill="x", padx=16, pady=5)
        ctk.CTkButton(
            panel, text="Delete Selected Face", height=42, corner_radius=11,
            fg_color="transparent", hover_color="#3a1518", border_width=1,
            border_color=RED, text_color=RED,
            font=ctk.CTkFont(size=13, weight="bold"),
            command=self.delete_selected_saved_face,
        ).pack(fill="x", padx=16, pady=5)
        ctk.CTkLabel(
            panel,
            text=(
                "Deleting removes that person's saved samples and the trained "
                "registered model. Other saved people stay. Train again after deleting."
            ),
            text_color=MUTED, font=ctk.CTkFont(size=12),
            justify="left", wraplength=320,
        ).pack(anchor="w", padx=18, pady=(14, 18))
        self.refresh_saved_faces()

    def refresh_saved_faces(self):
        if not hasattr(self, "saved_faces_list"):
            return
        for child in self.saved_faces_list.winfo_children():
            child.destroy()
        _, _, counts = load_registered_dataset()
        selected = self.saved_face_var.get()
        if selected not in counts:
            selected = next(iter(counts), "")
            self.saved_face_var.set(selected)
        if not counts:
            ctk.CTkLabel(
                self.saved_faces_list,
                text=(
                    "No saved faces yet.\n\n"
                    "Go to Register Face and register a person from camera."
                ),
                text_color=MUTED, font=ctk.CTkFont(size=14), justify="left",
            ).pack(anchor="w", padx=10, pady=14)
            self.saved_selected_label.configure(text="No person selected.")
        else:
            for name, count in counts.items():
                row = ctk.CTkFrame(
                    self.saved_faces_list, fg_color=PANEL_2, corner_radius=12,
                    border_width=1, border_color=BORDER,
                )
                row.pack(fill="x", padx=4, pady=5)
                ctk.CTkRadioButton(
                    row, text=f"{name}  ·  {count} samples",
                    variable=self.saved_face_var, value=name,
                    text_color=TEXT, fg_color=TEAL, hover_color=TEAL_LIGHT,
                    border_color=MUTED, font=ctk.CTkFont(size=14, weight="bold"),
                    command=self._update_saved_selection_label,
                ).pack(anchor="w", padx=14, pady=13)
            self._update_saved_selection_label()
        self.saved_faces_status.configure(text=self._registered_status_text())

    def _update_saved_selection_label(self):
        selected = self.saved_face_var.get()
        self.saved_selected_label.configure(
            text=selected if selected else "No person selected."
        )

    def train_from_saved_faces(self):
        self.saved_faces_status.configure(
            text="Training registered-user model…", text_color=AMBER
        )
        self.update_idletasks()
        try:
            summary = train_registered_model()
        except Exception as exc:
            self.saved_faces_status.configure(
                text=f"Training failed: {exc}", text_color=RED
            )
            return
        people = ", ".join(summary["people"])
        self.saved_faces_status.configure(
            text=(
                f"Training complete. People: {people}. "
                f"Samples: {summary['total_samples']}."
            ),
            text_color=TEAL_LIGHT,
        )
        self._refresh_status_labels()

    def _build_train(self):
        page = self._page_frame("Train Model")
        self._heading(page, "Train Model", "Train registered users for live recognition, or rerun the full benchmark experiment.")
        body = ctk.CTkFrame(page, fg_color="transparent")
        body.pack(fill="both", expand=True)
        body.grid_columnconfigure(0, weight=1)
        body.grid_columnconfigure(1, weight=1)
        body.grid_rowconfigure(0, weight=1)

        left = self._card(body)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        ctk.CTkLabel(left, text="Registered-User Model", text_color=TEXT, font=ctk.CTkFont(size=17, weight="bold")).pack(anchor="w", padx=16, pady=(16, 6))
        ctk.CTkLabel(
            left,
            text="Uses your locally registered face crops.\n\n• 2 or more people: PCA + SVM classifier\n• 1 person: PCA template-distance model\n• Unknown faces are rejected by confidence/distance checks\n\nRegister at least 2 people for the strongest demo.",
            text_color=MUTED, font=ctk.CTkFont(size=13), justify="left",
        ).pack(anchor="w", padx=16)
        self.train_registered_status = ctk.CTkLabel(left, text=self._registered_status_text(), text_color=TEAL_LIGHT, font=ctk.CTkFont(size=13), justify="left", wraplength=420)
        self.train_registered_status.pack(anchor="w", padx=16, pady=(14, 10))
        self._primary_button(left, "Train Registered Model", self.train_registered).pack(fill="x", padx=16, pady=5)
        self._secondary_button(left, "Register Another Face", lambda: self.show_page("Register Face")).pack(fill="x", padx=16, pady=5)

        right = self._card(body)
        right.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        ctk.CTkLabel(right, text="Benchmark Models — Olivetti + LFW", text_color=TEXT, font=ctk.CTkFont(size=17, weight="bold")).pack(anchor="w", padx=16, pady=(16, 6))
        best = self.olivetti.get("best_model_by_validation", "Not trained yet")
        ctk.CTkLabel(
            right,
            text=f"Seven supervised models with PCA/Eigenfaces, Grid Search CV, validation selection and held-out test evaluation.\n\nSelected model: {best}\n\nRerunning takes a few minutes and downloads datasets on first use.",
            text_color=MUTED, font=ctk.CTkFont(size=13), justify="left",
        ).pack(anchor="w", padx=16)
        self.benchmark_status = ctk.CTkLabel(right, text="Benchmark results are loaded from results/summary.json.", text_color=TEAL_LIGHT, font=ctk.CTkFont(size=13), justify="left", wraplength=420)
        self.benchmark_status.pack(anchor="w", padx=16, pady=(14, 10))
        self._primary_button(right, "Rerun Benchmark Training", self.train_benchmark).pack(fill="x", padx=16, pady=5)
        self._secondary_button(right, "View Model Comparison", lambda: self.show_page("Compare Models")).pack(fill="x", padx=16, pady=5)

    def _build_recognize(self):
        page = self._page_frame("Live Recognition")
        self._heading(page, "Live Face Recognition", "Show a registered face to the camera. The name and confidence appear in real time.", "●  CAMERA")
        body = ctk.CTkFrame(page, fg_color="transparent")
        body.pack(fill="both", expand=True)
        body.grid_columnconfigure(0, weight=3)
        body.grid_columnconfigure(1, weight=2)
        body.grid_rowconfigure(0, weight=1)

        camera_card = self._card(body)
        camera_card.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        self.recognize_camera_label = ctk.CTkLabel(
            camera_card,
            text="Camera preview will appear here.\n\nPress Start Recognition, or upload a face image.",
            text_color=MUTED, font=ctk.CTkFont(size=15), justify="center", wraplength=430,
        )
        self.recognize_camera_label.pack(fill="both", expand=True, padx=14, pady=14)

        panel = self._card(body)
        panel.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        ctk.CTkLabel(panel, text="IDENTITY RESULT", text_color=MUTED, font=ctk.CTkFont(size=11, weight="bold")).pack(anchor="w", padx=16, pady=(16, 4))
        self.result_name = ctk.CTkLabel(panel, text="Waiting for face…", text_color=TEXT, font=ctk.CTkFont(size=23, weight="bold"), wraplength=330, justify="left")
        self.result_name.pack(anchor="w", padx=16)
        self.result_detail = ctk.CTkLabel(panel, text="Register and train a face first for name recognition.", text_color=MUTED, font=ctk.CTkFont(size=13), justify="left", wraplength=330)
        self.result_detail.pack(anchor="w", padx=16, pady=(4, 12))
        row = ctk.CTkFrame(panel, fg_color="transparent")
        row.pack(fill="x", padx=16)
        ctk.CTkLabel(row, text="Confidence", text_color=MUTED, font=ctk.CTkFont(size=12)).pack(side="left")
        self.result_confidence = ctk.CTkLabel(row, text="--", text_color=TEAL_LIGHT, font=ctk.CTkFont(size=14, weight="bold"))
        self.result_confidence.pack(side="right")
        self.confidence_bar = ctk.CTkProgressBar(panel, height=11, corner_radius=99, fg_color=PANEL_2, progress_color=TEAL)
        self.confidence_bar.set(0)
        self.confidence_bar.pack(fill="x", padx=16, pady=(7, 14))
        self._primary_button(panel, "Start Recognition", self.start_recognition).pack(fill="x", padx=16, pady=5)
        self._secondary_button(panel, "Upload Face Image", self.upload_image).pack(fill="x", padx=16, pady=5)
        self._secondary_button(panel, "Stop Camera", self.stop_camera).pack(fill="x", padx=16, pady=5)
        self.recognize_status = ctk.CTkLabel(panel, text=self._registered_status_text(), text_color=MUTED, font=ctk.CTkFont(size=12), justify="left", wraplength=330)
        self.recognize_status.pack(anchor="w", padx=16, pady=(14, 16))

    def _build_compare(self):
        page = self._page_frame("Compare Models")
        self._heading(page, "Compare Models", "Real held-out test results loaded from the generated results files — not hard-coded values.")
        rows = load_result_rows("model_results.csv")
        table_card = self._card(page)
        table_card.pack(fill="x")
        headers = ["Model", "CV Acc.", "Val. F1", "Test Acc.", "Precision", "Recall", "Test F1", "Errors"]
        widths = [205, 95, 95, 105, 105, 95, 95, 75]
        for col, (header, width) in enumerate(zip(headers, widths)):
            table_card.grid_columnconfigure(col, minsize=width)
            ctk.CTkLabel(table_card, text=header, text_color=MUTED, font=ctk.CTkFont(size=11, weight="bold")).grid(row=0, column=col, sticky="w", padx=10, pady=(12, 6))
        if not rows:
            ctk.CTkLabel(table_card, text="No results yet. Run: python train_models.py", text_color=AMBER, font=ctk.CTkFont(size=13)).grid(row=1, column=0, columnspan=8, sticky="w", padx=10, pady=14)
        for r, row in enumerate(rows, start=1):
            values = [
                row.get("model", ""),
                f"{float(row.get('cv_accuracy', 0)) * 100:.1f}%",
                f"{float(row.get('validation_f1_macro', 0)) * 100:.1f}%",
                f"{float(row.get('test_accuracy', 0)) * 100:.1f}%",
                f"{float(row.get('test_precision_macro', 0)) * 100:.1f}%",
                f"{float(row.get('test_recall_macro', 0)) * 100:.1f}%",
                f"{float(row.get('test_f1_macro', 0)) * 100:.1f}%",
                row.get("test_errors", ""),
            ]
            bg = "#13233C" if r % 2 else PANEL
            for col, value in enumerate(values):
                ctk.CTkLabel(
                    table_card, text=value, fg_color=bg,
                    text_color=TEAL_LIGHT if col == 0 else TEXT,
                    font=ctk.CTkFont(size=13, weight="bold" if col == 0 else "normal"),
                    anchor="w",
                ).grid(row=r, column=col, sticky="ew", padx=2, pady=2, ipadx=8, ipady=6)
        ctk.CTkLabel(table_card, text="", font=ctk.CTkFont(size=4)).grid(row=len(rows) + 1, column=0, pady=4)

        bottom = ctk.CTkFrame(page, fg_color="transparent")
        bottom.pack(fill="both", expand=True, pady=(14, 0))
        bottom.grid_columnconfigure(0, weight=1)
        bottom.grid_columnconfigure(1, weight=1)
        chart = self._card(bottom)
        chart.grid(row=0, column=0, sticky="nsew", padx=(0, 7))
        ctk.CTkLabel(chart, text="Olivetti Comparison", text_color=TEXT, font=ctk.CTkFont(size=14, weight="bold")).pack(anchor="w", padx=14, pady=(12, 4))
        self._image_label(chart, RESULTS_DIR / "model_comparison.png", size=(470, 280)).pack(padx=10, pady=(0, 10), expand=True)
        lfw_card = self._card(bottom)
        lfw_card.grid(row=0, column=1, sticky="nsew", padx=(7, 0))
        lfw_title = "LFW Secondary Experiment"
        if self.lfw.get("status") == "completed":
            lfw_title += f" — best F1: {self.lfw.get('best_model', '')}"
        ctk.CTkLabel(lfw_card, text=lfw_title, text_color=TEXT, font=ctk.CTkFont(size=14, weight="bold")).pack(anchor="w", padx=14, pady=(12, 4))
        self._image_label(lfw_card, RESULTS_DIR / "lfw_model_comparison.png", size=(470, 280)).pack(padx=10, pady=(0, 10), expand=True)

    def _build_dataset(self):
        page = self._page_frame("Dataset")
        self._heading(page, "Dataset & Eigenfaces", "Olivetti baseline, LFW harder test, and PCA face features.")
        stats = ctk.CTkFrame(page, fg_color="transparent")
        stats.pack(fill="x")
        for i in range(4):
            stats.grid_columnconfigure(i, weight=1)
        split = self.olivetti.get("split", {})
        cards = [
            self._stat_card(stats, "Olivetti people", self.olivetti.get("people", 40), "400 images total"),
            self._stat_card(stats, "Train / Val / Test", f"{split.get('train', 280)} / {split.get('validation', 60)} / {split.get('test', 60)}", "Stratified 70/15/15"),
            self._stat_card(stats, "PCA components", self.olivetti.get("pca_components", 100), f"{self.olivetti.get('pca_explained_variance_percent', 0):.1f}% variance" if self.olivetti else "Eigenfaces"),
            self._stat_card(stats, "LFW images used", self.lfw.get("images_used", "--"), f"{self.lfw.get('people_with_at_least_20_images', '--')} people, harder real-world faces"),
        ]
        for i, card in enumerate(cards):
            card.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 6, 0 if i == 3 else 6))

        body = ctk.CTkFrame(page, fg_color="transparent")
        body.pack(fill="both", expand=True, pady=(14, 0))
        body.grid_columnconfigure(0, weight=3)
        body.grid_columnconfigure(1, weight=2)
        left = self._card(body)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 7))
        ctk.CTkLabel(left, text="One Sample From Each Olivetti Person", text_color=TEXT, font=ctk.CTkFont(size=14, weight="bold")).pack(anchor="w", padx=14, pady=(12, 4))
        self._image_label(left, RESULTS_DIR / "sample_faces.png", size=(610, 255)).pack(padx=10, pady=(0, 10), expand=True)
        right = self._card(body)
        right.grid(row=0, column=1, sticky="nsew", padx=(7, 0))
        ctk.CTkLabel(right, text="First Eigenfaces", text_color=TEXT, font=ctk.CTkFont(size=14, weight="bold")).pack(anchor="w", padx=14, pady=(12, 4))
        self._image_label(right, RESULTS_DIR / "eigenfaces.png", size=(390, 255)).pack(padx=10, pady=(0, 10), expand=True)

    def _build_about(self):
        page = self._page_frame("About Project")
        self._heading(page, "About Project", "Face Recognition using Supervised Machine Learning")
        card = self._card(page)
        card.pack(fill="both", expand=True)
        text = (
            "Course:  AIC354 — Machine Learning Fundamentals\n"
            "University:  COMSATS University Islamabad\n"
            "Student:  Muhammad Zaeem\n"
            "Registration No.:  SP25-BDS-030\n"
            "Instructor:  Ms. Naima Javed\n\n"
            "What this project does\n"
            "• Prepares labelled face images with grayscale conversion, resizing, normalisation and OpenCV face detection.\n"
            "• Uses PCA (Eigenfaces) to convert face pixels into compact, informative features.\n"
            "• Trains and compares KNN, Naive Bayes, Decision Tree, Logistic Regression, SVM, Random Forest and ANN (MLP).\n"
            "• Tunes hyperparameters with Grid Search cross-validation and evaluates accuracy, precision, recall, macro F1 and confusion matrices.\n"
            "• Uses Olivetti Faces as the controlled baseline and LFW as a harder real-world secondary experiment.\n"
            "• Provides live camera registration: a consenting user registers by moving their face at different angles, trains the local model, and is later recognised by name with an unknown-person check.\n\n"
            "Ethics and privacy\n"
            "Only public benchmark datasets and locally registered faces collected with consent are used. Registered face crops and the trained local model stay on this computer. The system is for academic demonstration, not for surveillance or high-security access control."
        )
        ctk.CTkLabel(card, text=text, text_color=TEXT, font=ctk.CTkFont(size=14), justify="left", wraplength=980).pack(anchor="nw", padx=22, pady=20)

    # ------------------------------------------------------------- actions
    def show_page(self, name: str):
        if self.current_page and self.current_page != name and self.camera_mode:
            self.stop_camera()
        for page_name, frame in self.pages.items():
            if page_name == name:
                frame.grid()
            else:
                frame.grid_remove()
        for page_name, button in self.nav_buttons.items():
            if page_name == name:
                button.configure(fg_color="#123B36", text_color="white", border_width=1, border_color="#1F5C52")
            else:
                button.configure(fg_color="transparent", text_color=MUTED, border_width=0)
        self.current_page = name
        if name == "Saved Faces":
            self.refresh_saved_faces()
        self._refresh_status_labels()

    def _registered_status_text(self) -> str:
        _, _, counts = load_registered_dataset()
        if not counts:
            return "No registered users yet. Register a face from camera to begin."
        people = ", ".join(f"{name} ({count})" for name, count in counts.items())
        model_state = "trained model ready" if MODEL_PATH.exists() else "model not trained yet"
        return f"Registered: {people}\nStatus: {model_state}."

    def _refresh_status_labels(self):
        text = self._registered_status_text()
        for attr in (
            "dashboard_status", "registered_users_label",
            "train_registered_status", "recognize_status",
        ):
            label = getattr(self, attr, None)
            if label is not None:
                label.configure(text=text)

    def _open_camera(self) -> bool:
        try:
            if self.cascade is None:
                self.cascade = get_face_cascade()
        except Exception as exc:
            self.camera_error = str(exc)
            return False
        if self.camera is not None and self.camera.isOpened():
            return True
        self.camera = cv2.VideoCapture(0)
        if not self.camera.isOpened():
            self.camera = None
            self.camera_error = (
                "Camera could not be opened. Check camera permission "
                "and close other camera apps."
            )
            return False
        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.camera_error = ""
        return True

    def start_registration(self):
        try:
            self.capture_name = safe_person_name(self.register_name.get())
        except ValueError as exc:
            self.capture_status.configure(text=str(exc), text_color=RED)
            return
        if not self._open_camera():
            self.capture_status.configure(
                text=self.camera_error or "Camera could not be opened.",
                text_color=RED,
            )
            return
        person_dir = REGISTERED_DIR / self.capture_name
        person_dir.mkdir(parents=True, exist_ok=True)
        existing = len(list(person_dir.glob("*.png")))
        self.capture_count = 0
        self.capture_start_index = existing
        self.frame_count = 0
        self.camera_mode = "register"
        self._hide_register_action_buttons()
        self.capture_progress.set(0)
        self.capture_status.configure(
            text=f"Registering {self.capture_name}: move face slowly left, right, up and down…",
            text_color=TEAL_LIGHT,
        )

    def start_recognition(self):
        if not MODEL_PATH.exists():
            self.result_name.configure(text="Model not trained yet", text_color=AMBER)
            self.result_detail.configure(text="Register a face, then go to Train Model and press Train Registered Model.")
            return
        if not self._open_camera():
            self.result_name.configure(text="Camera not available", text_color=RED)
            self.result_detail.configure(
                text=self.camera_error or "Check camera permission, or use Upload Face Image."
            )
            return
        self.frame_count = 0
        self.camera_mode = "recognize"
        self.result_name.configure(text="Looking for face…", text_color=TEXT)
        self.result_detail.configure(text="Show a registered face to the camera.")

    def stop_camera(self):
        self.camera_mode = None
        if self.camera is not None:
            self.camera.release()
            self.camera = None

    def _show_register_train_button(self):
        if hasattr(self, "register_train_button"):
            self.register_train_button.pack(
                fill="x", padx=16, pady=5, before=self.registered_users_label
            )

    def _hide_register_action_buttons(self):
        for attr in ("register_train_button", "register_recognize_button"):
            button = getattr(self, attr, None)
            if button is not None:
                button.pack_forget()

    def _registration_complete(self):
        self.stop_camera()
        self.register_camera_label.configure(
            image="",
            text=(
                "Registration complete. Camera is off.\n\n"
                "Now press Train Registered Model below."
            ),
        )
        self.capture_progress.set(1)
        self.capture_status.configure(
            text=(
                f"Registration complete for {self.capture_name} "
                f"({TARGET_CAPTURES} / {TARGET_CAPTURES}). Camera is off."
            ),
            text_color=TEAL_LIGHT,
        )
        self._show_register_train_button()
        self._refresh_status_labels()

    def train_from_register(self):
        self.capture_status.configure(
            text="Training registered-user model…", text_color=AMBER
        )
        self.update_idletasks()
        try:
            summary = train_registered_model()
        except Exception as exc:
            self.capture_status.configure(
                text=f"Training failed: {exc}", text_color=RED
            )
            return
        people = ", ".join(summary["people"])
        self.capture_status.configure(
            text=(
                f"Training complete. People: {people}. "
                f"Samples: {summary['total_samples']}.\n"
                "Now go to Live Recognition and show your face."
            ),
            text_color=TEAL_LIGHT,
        )
        self.register_train_button.pack_forget()
        self.register_recognize_button.pack(
            fill="x", padx=16, pady=5, before=self.registered_users_label
        )
        self._refresh_status_labels()

    def delete_selected_saved_face(self):
        """Delete the selected saved person's samples and the trained model."""
        name = self.saved_face_var.get().strip()
        if not name:
            messagebox.showwarning(
                "Delete Selected Face",
                "Select a saved person first, then press Delete.",
                parent=self,
            )
            return
        person_dir = (REGISTERED_DIR / safe_person_name(name)).resolve()
        if person_dir.parent != REGISTERED_DIR.resolve() or not person_dir.is_dir():
            self.saved_faces_status.configure(
                text=f"No saved face found for {name}.", text_color=AMBER
            )
            self.refresh_saved_faces()
            return
        confirmed = messagebox.askyesno(
            "Delete Selected Face",
            (
                f"Delete all saved face samples for {name}?\n\n"
                "The trained registered model will also be deleted. "
                "You can register and train again later."
            ),
            parent=self,
        )
        if not confirmed:
            return
        self.stop_camera()
        shutil.rmtree(person_dir)
        MODEL_PATH.unlink(missing_ok=True)
        self._hide_register_action_buttons()
        self.capture_progress.set(0)
        self.saved_face_var.set("")
        self.refresh_saved_faces()
        _, _, counts = load_registered_dataset()
        if counts:
            self.saved_faces_status.configure(
                text=(
                    f"Deleted {name}. Other saved faces are still here. "
                    "Press Train Registered Model to train again."
                ),
                text_color=AMBER,
            )
        else:
            self.saved_faces_status.configure(
                text=f"Deleted {name}. No saved faces remain.",
                text_color=AMBER,
            )
        self._refresh_status_labels()

    def train_registered(self):
        self.train_registered_status.configure(text="Training registered-user model…", text_color=AMBER)
        self.update_idletasks()
        try:
            summary = train_registered_model()
        except Exception as exc:
            self.train_registered_status.configure(text=f"Training failed: {exc}", text_color=RED)
            return
        people = ", ".join(summary["people"])
        self.train_registered_status.configure(
            text=(
                f"Training complete.\nPeople: {people}\n"
                f"Samples: {summary['total_samples']} · PCA components: {summary['pca_components']}\n"
                "Now open Live Recognition and show your face."
            ),
            text_color=TEAL_LIGHT,
        )
        self._refresh_status_labels()

    def train_benchmark(self):
        self.benchmark_status.configure(text="Benchmark training started in background. This can take a few minutes…", text_color=AMBER)

        def worker():
            try:
                import train_models

                summary = {"olivetti": train_models.run_olivetti()}
                try:
                    summary["lfw"] = train_models.run_lfw()
                except Exception as exc:
                    summary["lfw"] = {"status": "not_completed", "reason": str(exc)}
                (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
                message = "Benchmark training complete. Restart the app to refresh all result pages."
                color = TEAL_LIGHT
            except Exception as exc:
                message = f"Benchmark training failed: {exc}"
                color = RED
            self.after(0, lambda: self.benchmark_status.configure(text=message, text_color=color))

        threading.Thread(target=worker, daemon=True).start()

    def upload_image(self):
        from tkinter import filedialog

        path = filedialog.askopenfilename(
            title="Select a face image",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp"), ("All files", "*.*")],
        )
        if not path:
            return
        frame = cv2.imread(path)
        if frame is None:
            self.result_name.configure(text="Could not read image", text_color=RED)
            return
        self.stop_camera()
        detected = detect_largest_face(frame, self.cascade)
        if detected is None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            face = cv2.equalizeHist(cv2.resize(gray, (64, 64)))
            self.result_detail.configure(text="No frontal face was detected, so the whole image was resized and checked.")
            box = None
        else:
            x, y, w, h, face = detected
            box = (x, y, w, h)
        self._show_frame(frame, self.recognize_camera_label, box=box)
        self._predict_and_show(face)

    def _predict_and_show(self, face_gray):
        try:
            result = predict_registered_face(face_gray)
        except Exception as exc:
            self.result_name.configure(text="Recognition unavailable", text_color=AMBER)
            self.result_detail.configure(text=str(exc))
            self.result_confidence.configure(text="--")
            self.confidence_bar.set(0)
            return result if False else None
        confidence = float(result["confidence"])
        if result["is_unknown"]:
            self.result_name.configure(text="Unknown Person", text_color=AMBER)
            self.result_detail.configure(
                text=f"Closest registered label: {result['predicted_label']}. Confidence/distance was below the safety threshold, so the face was not accepted."
            )
        else:
            self.result_name.configure(text=result["name"], text_color=TEAL_LIGHT)
            detail = "Known registered person · Access allowed"
            if result.get("top3"):
                detail += "\nTop matches: " + ", ".join(
                    f"{name} {score * 100:.0f}%" for name, score in result["top3"]
                )
            self.result_detail.configure(text=detail)
        self.result_confidence.configure(text=f"{confidence * 100:.0f}%")
        self.confidence_bar.set(max(0.0, min(1.0, confidence)))
        return result

    def _show_frame(self, frame_bgr, label, box=None, overlay_text=""):
        frame = frame_bgr.copy()
        if box is not None:
            x, y, w, h = box
            cv2.rectangle(frame, (x, y), (x + w, y + h), (45, 212, 191), 3)
            if overlay_text:
                cv2.putText(
                    frame, overlay_text, (x, max(28, y - 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (45, 212, 191), 2, cv2.LINE_AA,
                )
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        # Fit inside the camera card while keeping aspect ratio.
        image.thumbnail((760, 560))
        photo = ctk.CTkImage(light_image=image, dark_image=image, size=image.size)
        label.configure(image=photo, text="")
        label.image = photo

    def _camera_loop(self):
        try:
            if self.camera_mode and self.camera is not None and self.camera.isOpened():
                ok, frame = self.camera.read()
                if not ok:
                    if self.camera_mode == "register":
                        self.capture_status.configure(text="Camera frame could not be read.", text_color=RED)
                    else:
                        self.result_detail.configure(text="Camera frame could not be read.")
                    self.stop_camera()
                else:
                    self.frame_count += 1
                    detected = detect_largest_face(frame, self.cascade)
                    box = detected[:4] if detected else None
                    face = detected[4] if detected else None

                    if self.camera_mode == "register":
                        overlay = "Move face slowly"
                        if face is not None and self.frame_count % 5 == 0 and self.capture_count < TARGET_CAPTURES:
                            person_dir = REGISTERED_DIR / self.capture_name
                            person_dir.mkdir(parents=True, exist_ok=True)
                            index = self.capture_start_index + self.capture_count + 1
                            cv2.imwrite(str(person_dir / f"face_{index:03d}.png"), face)
                            self.capture_count += 1
                            self.capture_progress.set(self.capture_count / TARGET_CAPTURES)
                            self.capture_status.configure(
                                text=f"Captured {self.capture_count} / {TARGET_CAPTURES} — keep moving face at different angles…",
                                text_color=TEAL_LIGHT,
                            )
                            if self.capture_count >= TARGET_CAPTURES:
                                self._registration_complete()
                        self._show_frame(frame, self.register_camera_label, box=box, overlay_text=overlay if face is not None else "No face detected")

                    elif self.camera_mode == "recognize":
                        overlay = ""
                        if face is not None and self.frame_count % 3 == 0:
                            result = self._predict_and_show(face)
                            if result:
                                overlay = f"{result['name']}  {result['confidence'] * 100:.0f}%"
                        elif face is None:
                            self.result_name.configure(text="No face detected", text_color=AMBER)
                            self.result_detail.configure(text="Face the camera in good light.")
                            self.result_confidence.configure(text="--")
                            self.confidence_bar.set(0)
                        self._show_frame(frame, self.recognize_camera_label, box=box, overlay_text=overlay)
        except Exception as exc:
            mode = self.camera_mode
            self.stop_camera()
            message = f"Camera stopped because of an error: {exc}"
            if mode == "register":
                self.capture_status.configure(text=message, text_color=RED)
            elif mode == "recognize":
                self.result_name.configure(text="Camera error", text_color=RED)
                self.result_detail.configure(text=message)
        finally:
            self.after(35, self._camera_loop)

    def on_close(self):
        self.stop_camera()
        self.destroy()


def main() -> None:
    parser = argparse.ArgumentParser(description="FaceRecog AI desktop GUI")
    parser.add_argument("--smoke-test", action="store_true", help="Open briefly and exit (for testing)")
    parser.add_argument("--page", default="Dashboard", help="Page to open first")
    args = parser.parse_args()
    app = FaceRecogApp()
    if args.page in app.pages:
        app.show_page(args.page)
    if args.smoke_test:
        app.after(700, app.on_close)
        print("GUI smoke test: window created successfully")
    app.mainloop()


if __name__ == "__main__":
    main()
