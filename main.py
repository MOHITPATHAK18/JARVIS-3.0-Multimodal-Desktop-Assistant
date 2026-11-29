import os
import re
import time
import queue
import threading
import subprocess
import webbrowser
from pathlib import Path
from urllib.parse import quote_plus

import tkinter as tk
from tkinter import ttk, scrolledtext

import cv2
import mediapipe as mp
import numpy as np
import pyautogui
import speech_recognition as sr
import pyttsx3
import keyboard
from PIL import Image, ImageTk


class JarvisUI:
    def __init__(self, root):
        self.root = root
        self.root.title("JARVIS 3.0 - Multimodal Assistant")
        self.root.geometry("1200x800")
        self.root.configure(bg="#0a0a1a")

        self.running = True
        self.message_queue = queue.Queue()
        self.speech_lock = threading.Lock()

        # Initialize voice components. Keep the GUI usable if a microphone
        # is unavailable; voice control will show a helpful message.
        try:
            self.voice_engine = pyttsx3.init()
        except Exception:
            self.voice_engine = None

        self.recognizer = sr.Recognizer()
        try:
            self.microphone = sr.Microphone()
            self.microphone_error = None
        except Exception as exc:
            self.microphone = None
            self.microphone_error = str(exc)

        # MediaPipe 0.10.21 provides the legacy solutions API used here.
        self.mp_hands = mp.solutions.hands
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils

        # Control flags
        self.voice_active = False
        self.motion_active = False
        self.camera_active = False
        self.cap = None

        # Gesture state
        self.last_gesture = "None"
        self.gesture_cooldown = 0

        self.setup_ui()
        self.process_messages()

        if self.microphone is not None:
            self.calibrate_microphone()
        else:
            self.log_message(
                f"Microphone is unavailable: {self.microphone_error}. "
                "Install PyAudio to enable voice control."
            )

        if self.voice_engine is None:
            self.log_message("Text-to-speech engine could not be initialized.")

    def setup_ui(self):
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)

        header_frame = ttk.Frame(main_frame)
        header_frame.pack(fill=tk.X, pady=(0, 20))

        title_label = tk.Label(
            header_frame,
            text="JARVIS 3.0",
            font=("Arial", 32, "bold"),
            fg="#00ff00",
            bg="#0a0a1a",
        )
        title_label.pack(side=tk.LEFT)

        subtitle_label = tk.Label(
            header_frame,
            text="Voice & Motion Controlled Assistant",
            font=("Arial", 14),
            fg="#cccccc",
            bg="#0a0a1a",
        )
        subtitle_label.pack(side=tk.LEFT, padx=(20, 0))

        self.status_var = tk.StringVar(value="System Ready")
        status_label = tk.Label(
            header_frame,
            textvariable=self.status_var,
            font=("Arial", 12),
            fg="#ffff00",
            bg="#0a0a1a",
        )
        status_label.pack(side=tk.RIGHT)

        content_frame = ttk.Frame(main_frame)
        content_frame.pack(fill=tk.BOTH, expand=True)

        # Left panel: camera feed and controls
        left_frame = ttk.Frame(content_frame)
        left_frame.pack(
            side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10)
        )

        cam_frame = ttk.LabelFrame(
            left_frame, text="Motion Capture Feed", padding=10
        )
        cam_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))

        self.camera_label = tk.Label(
            cam_frame,
            text="Camera Feed\n[Click Start Camera]",
            bg="#000000",
            fg="#ffffff",
            font=("Arial", 12),
            width=60,
            height=20,
        )
        self.camera_label.pack(fill=tk.BOTH, expand=True)

        controls_frame = ttk.Frame(left_frame)
        controls_frame.pack(fill=tk.X, pady=5)

        voice_frame = ttk.LabelFrame(
            controls_frame, text="Voice Control", padding=10
        )
        voice_frame.pack(fill=tk.X, pady=5)

        self.voice_btn = ttk.Button(
            voice_frame,
            text="Start Voice Control",
            command=self.toggle_voice,
        )
        self.voice_btn.pack(side=tk.LEFT, padx=(0, 10))

        self.voice_status = tk.Label(
            voice_frame,
            text="Voice: OFF",
            fg="red",
            bg="#0a0a1a",
            font=("Arial", 10, "bold"),
        )
        self.voice_status.pack(side=tk.LEFT)

        motion_frame = ttk.LabelFrame(
            controls_frame, text="Motion Control", padding=10
        )
        motion_frame.pack(fill=tk.X, pady=5)

        self.motion_btn = ttk.Button(
            motion_frame,
            text="Start Motion Control",
            command=self.toggle_motion,
        )
        self.motion_btn.pack(side=tk.LEFT, padx=(0, 10))

        self.motion_status = tk.Label(
            motion_frame,
            text="Motion: OFF",
            fg="red",
            bg="#0a0a1a",
            font=("Arial", 10, "bold"),
        )
        self.motion_status.pack(side=tk.LEFT)

        self.camera_btn = ttk.Button(
            motion_frame,
            text="Start Camera",
            command=self.toggle_camera,
        )
        self.camera_btn.pack(side=tk.RIGHT)

        # Right panel: console and command help
        right_frame = ttk.Frame(content_frame)
        right_frame.pack(
            side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(10, 0)
        )

        console_frame = ttk.LabelFrame(
            right_frame, text="JARVIS Console", padding=10
        )
        console_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))

        self.console = scrolledtext.ScrolledText(
            console_frame,
            height=15,
            width=50,
            bg="#000000",
            fg="#00ff00",
            font=("Consolas", 10),
            insertbackground="#00ff00",
        )
        self.console.pack(fill=tk.BOTH, expand=True)
        self.console.insert(tk.END, "JARVIS 3.0 Initialized...\n")
        self.console.insert(
            tk.END, "System ready for voice and motion commands.\n\n"
        )

        info_frame = ttk.LabelFrame(
            right_frame, text="Gesture & Voice Commands", padding=10
        )
        info_frame.pack(fill=tk.BOTH, expand=True)

        gesture_info = """
Hand gestures (start Camera + Motion Control):
• Pinch: Left click
• Point: Move mouse
• Thumbs up: Volume up
• Thumbs down: Volume down
• Open palm: Play/pause media

Voice commands (start Voice Control):
• "Open YouTube / Google / Gmail / ChatGPT"
• "Open WhatsApp / GitHub / Instagram / LinkedIn"
• "Open Notepad / Calculator / Paint / VS Code"
• "Search Google for [your words]"
• "Volume up" or "Volume down"
• "Scroll up" or "Scroll down"
• "Click" or "Right click"
• "Take screenshot"
• "What can you do?"
        """

        info_text = tk.Text(
            info_frame,
            height=12,
            width=50,
            bg="#0a0a1a",
            fg="#cccccc",
            font=("Arial", 10),
            wrap=tk.WORD,
        )
        info_text.pack(fill=tk.BOTH, expand=True)
        info_text.insert(tk.END, gesture_info)
        info_text.config(state=tk.DISABLED)

        gesture_frame = ttk.Frame(right_frame)
        gesture_frame.pack(fill=tk.X, pady=5)

        self.current_gesture = tk.StringVar(value="Current Gesture: None")
        gesture_label = tk.Label(
            gesture_frame,
            textvariable=self.current_gesture,
            font=("Arial", 12, "bold"),
            fg="#00ffff",
            bg="#0a0a1a",
        )
        gesture_label.pack()

    def calibrate_microphone(self):
        """Calibrate microphone for ambient noise."""
        if self.microphone is None:
            return
        try:
            with self.microphone as source:
                self.recognizer.adjust_for_ambient_noise(source, duration=1)
            self.log_message("Microphone calibrated successfully.")
        except Exception as exc:
            self.log_message(f"Microphone calibration failed: {exc}")

    def toggle_voice(self):
        """Turn voice recognition on or off."""
        if not self.voice_active:
            if self.microphone is None:
                self.log_message(
                    "Voice control cannot start because no microphone is available. "
                    "Check PyAudio and your microphone."
                )
                return

            self.voice_active = True
            self.voice_btn.config(text="Stop Voice Control")
            self.voice_status.config(text="Voice: ON", fg="green")
            self.log_message("Voice control activated. Say 'Open YouTube'.")
            threading.Thread(target=self.voice_listener, daemon=True).start()
        else:
            self.voice_active = False
            self.voice_btn.config(text="Start Voice Control")
            self.voice_status.config(text="Voice: OFF", fg="red")
            self.log_message("Voice control deactivated.")

    def toggle_motion(self):
        """Turn hand-gesture control on or off."""
        if not self.motion_active:
            self.motion_active = True
            self.motion_btn.config(text="Stop Motion Control")
            self.motion_status.config(text="Motion: ON", fg="green")
            self.log_message("Motion control activated.")
        else:
            self.motion_active = False
            self.motion_btn.config(text="Start Motion Control")
            self.motion_status.config(text="Motion: OFF", fg="red")
            self.log_message("Motion control deactivated.")

    def toggle_camera(self):
        """Turn the camera feed on or off."""
        if self.camera_active:
            self.stop_camera()
        else:
            self.start_camera()

    def start_camera(self):
        """Open the default camera and start its processing thread."""
        if self.camera_active:
            return

        try:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                self.cap.release()
                self.cap = None
                self.log_message(
                    "Camera could not be opened. Check camera permissions or connection."
                )
                return

            self.camera_active = True
            self.camera_btn.config(text="Stop Camera")
            self.log_message("Camera started.")
            threading.Thread(
                target=self.update_camera_feed, daemon=True
            ).start()
        except Exception as exc:
            self.camera_active = False
            if self.cap is not None:
                self.cap.release()
                self.cap = None
            self.log_message(f"Failed to start camera: {exc}")

    def stop_camera(self):
        """Stop camera capture and reset the preview."""
        self.camera_active = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None

        self.camera_btn.config(text="Start Camera")
        self.camera_label.config(image="", text="Camera Feed\n[Click Start Camera]")
        self.camera_label.image = None
        self.log_message("Camera stopped.")

    def voice_listener(self):
        """Listen continuously for voice commands on a background thread."""
        try:
            with self.microphone as source:
                while self.voice_active and self.running:
                    self.message_queue.put(("status", "Listening..."))
                    try:
                        audio = self.recognizer.listen(
                            source, timeout=1, phrase_time_limit=5
                        )
                    except sr.WaitTimeoutError:
                        continue

                    self.message_queue.put(("status", "Processing..."))
                    try:
                        command = self.recognizer.recognize_google(audio).lower()
                        self.log_message(f"Voice command: {command}")
                        self.process_voice_command(command)
                    except sr.UnknownValueError:
                        self.log_message("Sorry, I could not understand that.")
                    except sr.RequestError as exc:
                        self.log_message(f"Speech recognition service error: {exc}")
                        time.sleep(1)
                    except Exception as exc:
                        self.log_message(f"Voice recognition error: {exc}")

        except Exception as exc:
            self.log_message(f"Microphone listener error: {exc}")
            self.voice_active = False
            self.message_queue.put(("voice_state", False))
        finally:
            self.message_queue.put(("status", "System Ready"))

    @staticmethod
    def _clean_command(command):
        """Normalize recognized speech and remove a leading wake word."""
        command = re.sub(r"\s+", " ", command.lower().strip())
        command = re.sub(r"^(hey\s+)?jarvis[\s,:-]*", "", command)
        return command.strip()

    def process_voice_command(self, command):
        """Interpret spoken commands and run the requested action."""
        try:
            command = self._clean_command(command)
            if not command:
                return

            # Search the web using a spoken query.
            search_match = re.match(
                r"^(?:search google for|search for|google)\s+(.+)$", command
            )
            if search_match:
                query = search_match.group(1).strip()
                webbrowser.open_new_tab(
                    "https://www.google.com/search?q=" + quote_plus(query)
                )
                self.log_message(f"Searching Google for: {query}")
                self.speak(f"Searching Google for {query}")
                return

            # Open, launch, or start a website/application.
            open_match = re.match(
                r"^(?:please\s+)?(?:open|launch|start)\s+(?:the\s+)?(.+?)(?:\s+please)?$",
                command,
            )
            if open_match:
                app_name = open_match.group(1).strip()
                if app_name == "camera":
                    self.start_camera()
                elif app_name in ("motion", "motion control"):
                    if not self.motion_active:
                        self.toggle_motion()
                else:
                    self.open_application(app_name)
                return

            if command in ("stop camera", "close camera"):
                self.stop_camera()
            elif command in ("start motion", "start motion control"):
                if not self.motion_active:
                    self.toggle_motion()
            elif command in ("stop motion", "stop motion control"):
                if self.motion_active:
                    self.toggle_motion()
            elif command in ("volume up", "increase volume", "turn volume up"):
                self.volume_up()
            elif command in ("volume down", "decrease volume", "turn volume down"):
                self.volume_down()
            elif command in ("scroll up", "page up"):
                pyautogui.scroll(5)
                self.speak("Scrolling up")
            elif command in ("scroll down", "page down"):
                pyautogui.scroll(-5)
                self.speak("Scrolling down")
            elif command in ("right click", "right-click"):
                pyautogui.rightClick()
                self.speak("Right click executed")
            elif command in ("click", "left click"):
                pyautogui.click()
                self.speak("Click executed")
            elif "screenshot" in command or "take a screenshot" in command:
                self.take_screenshot()
            elif "what can you do" in command or "help" == command:
                self.explain_capabilities()
            else:
                self.speak(f"I heard: {command}")
                self.log_message(f"No action is set up for: {command}")

        except Exception as exc:
            self.log_message(f"Command execution error: {exc}")

    @staticmethod
    def _normalize_app_name(app_name):
        app_name = app_name.lower().strip()
        app_name = re.sub(r"\bplease\b", "", app_name)
        app_name = re.sub(r"[^a-z0-9 ]", " ", app_name)
        return re.sub(r"\s+", " ", app_name).strip()

    def open_application(self, app_name):
        """Open a supported website, Windows application, or user folder."""
        requested_name = self._normalize_app_name(app_name)

        aliases = {
            "you tube": "youtube",
            "youtube website": "youtube",
            "you tube music": "youtube music",
            "chat gpt": "chatgpt",
            "git hub": "github",
            "whats app": "whatsapp",
            "insta": "instagram",
            "fb": "facebook",
            "linked in": "linkedin",
            "maps": "google maps",
            "map": "google maps",
            "drive": "google drive",
            "calendar": "google calendar",
            "docs": "google docs",
            "google document": "google docs",
            "sheets": "google sheets",
            "spreadsheet": "google sheets",
            "meet": "google meet",
            "stack overflow": "stackoverflow",
            "twitter": "x",
            "vs code": "vscode",
            "visual studio code": "vscode",
            "code editor": "vscode",
            "file manager": "file explorer",
            "explorer": "file explorer",
            "cmd": "command prompt",
            "powershell terminal": "powershell",
            "task manager": "task manager",
            "downloads folder": "downloads",
            "documents folder": "documents",
        }
        app_name = aliases.get(requested_name, requested_name)

        websites = {
            "youtube": "https://www.youtube.com",
            "youtube music": "https://music.youtube.com",
            "google": "https://www.google.com",
            "gmail": "https://mail.google.com",
            "chatgpt": "https://chatgpt.com",
            "github": "https://github.com",
            "whatsapp": "https://web.whatsapp.com",
            "instagram": "https://www.instagram.com",
            "facebook": "https://www.facebook.com",
            "linkedin": "https://www.linkedin.com",
            "google maps": "https://maps.google.com",
            "google drive": "https://drive.google.com",
            "google calendar": "https://calendar.google.com",
            "google docs": "https://docs.google.com",
            "google sheets": "https://sheets.google.com",
            "google meet": "https://meet.google.com",
            "stackoverflow": "https://stackoverflow.com",
            "reddit": "https://www.reddit.com",
            "spotify": "https://open.spotify.com",
            "netflix": "https://www.netflix.com",
            "amazon": "https://www.amazon.in",
            "x": "https://x.com",
        }

        # These are Windows executable names. Office apps and VS Code are
        # launched through Windows' Start command because their install paths
        # can differ from computer to computer.
        windows_commands = {
            "chrome": ["cmd.exe", "/c", "start", "", "chrome"],
            "notepad": ["notepad.exe"],
            "calculator": ["calc.exe"],
            "paint": ["mspaint.exe"],
            "file explorer": ["explorer.exe"],
            "task manager": ["taskmgr.exe"],
            "command prompt": ["cmd.exe"],
            "powershell": ["powershell.exe"],
            "terminal": ["powershell.exe"],
            "control panel": ["control.exe"],
            "snipping tool": ["snippingtool.exe"],
            "word": ["cmd.exe", "/c", "start", "", "winword"],
            "microsoft word": ["cmd.exe", "/c", "start", "", "winword"],
            "excel": ["cmd.exe", "/c", "start", "", "excel"],
            "microsoft excel": ["cmd.exe", "/c", "start", "", "excel"],
            "powerpoint": ["cmd.exe", "/c", "start", "", "powerpnt"],
            "vscode": ["cmd.exe", "/c", "start", "", "code"],
            "visual studio": ["cmd.exe", "/c", "start", "", "code"],
        }

        user_folders = {
            "downloads": "Downloads",
            "documents": "Documents",
            "pictures": "Pictures",
            "music": "Music",
            "videos": "Videos",
            "desktop": "Desktop",
        }

        try:
            if app_name in websites:
                webbrowser.open_new_tab(websites[app_name])
                self.log_message(f"Opening {app_name} in your browser.")
                self.speak(f"Opening {app_name}")
                return

            if app_name in user_folders:
                folder_path = Path.home() / user_folders[app_name]
                if not folder_path.exists():
                    self.log_message(f"Folder not found: {folder_path}")
                    self.speak(f"I could not find your {app_name} folder")
                    return
                os.startfile(str(folder_path))
                self.log_message(f"Opening {app_name} folder.")
                return

            if app_name == "settings":
                os.startfile("ms-settings:")
                self.log_message("Opening Windows Settings.")
                return

            if app_name == "camera":
                os.startfile("microsoft.windows.camera:")
                self.log_message("Opening Windows Camera.")
                return

            if app_name in windows_commands:
                subprocess.Popen(windows_commands[app_name])
                self.log_message(f"Opening {app_name}.")
                self.speak(f"Opening {app_name}")
                return

            self.log_message(
                f"I do not have an app or website named '{requested_name}'. "
                "Try saying 'What can you do?' for examples."
            )
            self.speak(f"I do not know how to open {requested_name}")

        except FileNotFoundError:
            self.log_message(
                f"Could not find {app_name}. It may not be installed or available in PATH."
            )
            self.speak(f"{app_name} was not found on this computer")
        except Exception as exc:
            self.log_message(f"Failed to open {app_name}: {exc}")

    def volume_up(self):
        """Increase system volume."""
        for _ in range(5):
            keyboard.press_and_release("volume up")
        self.speak("Volume increased")
        self.log_message("Volume increased.")

    def volume_down(self):
        """Decrease system volume."""
        for _ in range(5):
            keyboard.press_and_release("volume down")
        self.speak("Volume decreased")
        self.log_message("Volume decreased.")

    def take_screenshot(self):
        """Take a screenshot and save it in the current project folder."""
        try:
            screenshot = pyautogui.screenshot()
            filename = f"screenshot_{int(time.time())}.png"
            screenshot.save(filename)
            self.speak("Screenshot taken and saved")
            self.log_message(f"Screenshot saved as {filename}")
        except Exception as exc:
            self.log_message(f"Could not take screenshot: {exc}")

    def explain_capabilities(self):
        """Tell the user some supported voice commands."""
        self.speak(
            "I can open YouTube, Google, Gmail, ChatGPT, WhatsApp, GitHub, "
            "Instagram, LinkedIn, Google Drive, Spotify, and Windows apps "
            "such as Notepad, Calculator, Paint, and File Explorer. "
            "I can also search Google, control volume, scroll, click, "
            "take screenshots, and use hand gestures."
        )
        self.log_message("Capabilities explained.")

    def speak(self, text):
        """Speak text using pyttsx3 without running two speech loops together."""
        if self.voice_engine is None:
            return

        def _speak():
            try:
                with self.speech_lock:
                    self.voice_engine.say(str(text))
                    self.voice_engine.runAndWait()
            except Exception as exc:
                self.log_message(f"Text-to-speech error: {exc}")

        threading.Thread(target=_speak, daemon=True).start()

    def update_camera_feed(self):
        """Read camera frames, process MediaPipe landmarks, and queue previews."""
        camera = self.cap
        if camera is None:
            return

        try:
            with self.mp_hands.Hands(
                min_detection_confidence=0.7,
                min_tracking_confidence=0.5,
                max_num_hands=1,
            ) as hands:
                with self.mp_pose.Pose(
                    min_detection_confidence=0.7,
                    min_tracking_confidence=0.5,
                ) as pose:
                    while self.camera_active and self.running and camera.isOpened():
                        success, frame = camera.read()
                        if not success:
                            self.log_message("Could not read a frame from the camera.")
                            break

                        frame = cv2.flip(frame, 1)
                        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                        hand_results = hands.process(rgb_frame)
                        pose_results = pose.process(rgb_frame)

                        if hand_results.multi_hand_landmarks:
                            for hand_landmarks in hand_results.multi_hand_landmarks:
                                self.mp_drawing.draw_landmarks(
                                    frame,
                                    hand_landmarks,
                                    self.mp_hands.HAND_CONNECTIONS,
                                )
                                if self.motion_active:
                                    self.process_gestures(hand_landmarks, frame)

                        if pose_results.pose_landmarks:
                            self.mp_drawing.draw_landmarks(
                                frame,
                                pose_results.pose_landmarks,
                                self.mp_pose.POSE_CONNECTIONS,
                            )

                        preview_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        self.message_queue.put(("camera", preview_rgb))

                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            self.message_queue.put(("camera_stop", None))
                            break

        except Exception as exc:
            self.log_message(f"Camera processing error: {exc}")
        finally:
            if self.camera_active:
                self.message_queue.put(("camera_finished", None))

    def process_gestures(self, hand_landmarks, frame):
        """Recognize a few hand gestures and trigger their actions."""
        if self.gesture_cooldown > 0:
            self.gesture_cooldown -= 1
            return

        landmarks = hand_landmarks.landmark
        thumb_tip = landmarks[self.mp_hands.HandLandmark.THUMB_TIP]
        index_tip = landmarks[self.mp_hands.HandLandmark.INDEX_FINGER_TIP]
        middle_tip = landmarks[self.mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
        ring_tip = landmarks[self.mp_hands.HandLandmark.RING_FINGER_TIP]

        thumb_index_dist = np.sqrt(
            (thumb_tip.x - index_tip.x) ** 2
            + (thumb_tip.y - index_tip.y) ** 2
        )

        gesture = "None"

        if thumb_index_dist < 0.05:
            gesture = "Click"
            pyautogui.click()
            self.gesture_cooldown = 20
        elif index_tip.y < thumb_tip.y and index_tip.y < middle_tip.y:
            gesture = "Pointing"
            screen_width, screen_height = pyautogui.size()
            screen_x = int(index_tip.x * screen_width)
            screen_y = int(index_tip.y * screen_height)
            pyautogui.moveTo(screen_x, screen_y, duration=0.1)
        elif thumb_tip.y < index_tip.y and thumb_tip.y < ring_tip.y:
            gesture = "Thumbs Up"
            self.volume_up()
            self.gesture_cooldown = 30
        elif thumb_tip.y > index_tip.y and thumb_tip.y > ring_tip.y:
            gesture = "Thumbs Down"
            self.volume_down()
            self.gesture_cooldown = 30
        elif all(
            landmarks[index].y < landmarks[self.mp_hands.HandLandmark.WRIST].y
            for index in (
                self.mp_hands.HandLandmark.THUMB_TIP,
                self.mp_hands.HandLandmark.INDEX_FINGER_TIP,
                self.mp_hands.HandLandmark.MIDDLE_FINGER_TIP,
            )
        ):
            gesture = "Open Palm"
            keyboard.press_and_release("play/pause media")
            self.gesture_cooldown = 30

        if gesture != "None" and gesture != self.last_gesture:
            self.last_gesture = gesture
            self.message_queue.put(("gesture", gesture))
            self.log_message(f"Gesture detected: {gesture}")

    def process_messages(self):
        """Apply queued worker-thread updates safely on the Tkinter thread."""
        if not self.running:
            return

        try:
            while True:
                msg_type, data = self.message_queue.get_nowait()

                if msg_type == "camera":
                    image = Image.fromarray(data)
                    resampling = getattr(Image, "Resampling", Image)
                    image = image.resize((640, 480), resampling.LANCZOS)
                    photo = ImageTk.PhotoImage(image=image)
                    self.camera_label.config(image=photo, text="")
                    self.camera_label.image = photo
                elif msg_type == "gesture":
                    self.current_gesture.set(f"Current Gesture: {data}")
                elif msg_type == "status":
                    self.status_var.set(data)
                elif msg_type == "log":
                    self.console.insert(tk.END, data)
                    self.console.see(tk.END)
                elif msg_type == "voice_state":
                    self.voice_active = bool(data)
                    self.voice_btn.config(
                        text="Stop Voice Control" if self.voice_active else "Start Voice Control"
                    )
                    self.voice_status.config(
                        text="Voice: ON" if self.voice_active else "Voice: OFF",
                        fg="green" if self.voice_active else "red",
                    )
                elif msg_type in ("camera_stop", "camera_finished"):
                    self.camera_active = False
                    if self.cap is not None:
                        self.cap.release()
                        self.cap = None
                    self.camera_btn.config(text="Start Camera")
                    self.camera_label.config(
                        image="", text="Camera Feed\n[Click Start Camera]"
                    )
                    self.camera_label.image = None

        except queue.Empty:
            pass

        self.root.after(30, self.process_messages)

    def log_message(self, message):
        """Queue a timestamped console message for the UI thread."""
        timestamp = time.strftime("%H:%M:%S")
        formatted_message = f"[{timestamp}] {message}\n"
        self.message_queue.put(("log", formatted_message))

    def on_closing(self):
        """Stop background work and close the application cleanly."""
        self.running = False
        self.voice_active = False
        self.motion_active = False
        self.camera_active = False

        if self.cap is not None:
            self.cap.release()
            self.cap = None

        try:
            cv2.destroyAllWindows()
        except Exception:
            pass

        self.root.destroy()


def main():
    root = tk.Tk()
    app = JarvisUI(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()


if __name__ == "__main__":
    main()
