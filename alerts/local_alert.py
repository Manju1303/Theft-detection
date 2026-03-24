"""
alerts/local_alert.py
Local alert channel: console log + optional sound file playback.
No internet required. Works completely offline.
"""

import logging
import os
import threading
from datetime import datetime

logger = logging.getLogger(__name__)


class LocalChannel:
    """Console logging and optional audio alert."""

    def __init__(self, config: dict):
        self.sound_file      = config.get("sound_file", "alerts/alert.wav")
        self.log_to_console  = config.get("log_to_console", True)
        self.enable_voice    = config.get("enable_voice", True)
        self._sound_available = self._check_sound()
        self._tts_engine      = self._init_tts()

    def _init_tts(self):
        if not self.enable_voice: return None
        try:
            import pyttsx3
            engine = pyttsx3.init()
            engine.setProperty('rate', 150)
            return engine
        except ImportError:
            logger.warning("pyttsx3 not installed. Voice alerts disabled.")
            return None

    def send(self, alert):
        if self.log_to_console:
            ts = datetime.fromtimestamp(alert.timestamp).strftime("%H:%M:%S")
            print(f"\n{'='*60}")
            print(f"  🚨 SECURITY ALERT [{ts}]")
            print(f"  Type       : {alert.event_type.upper()}")
            print(f"  Camera     : {alert.camera_name}")
            print(f"  Confidence : {alert.confidence:.0%}")
            print(f"  Message    : {alert.message}")
            print(f"{'='*60}\n")

        if self._sound_available:
            t = threading.Thread(target=self._play_sound, daemon=True)
            t.start()
            
        if self._tts_engine:
            t = threading.Thread(target=self._speak, args=(alert.message,), daemon=True)
            t.start()

    def _speak(self, text):
        try:
            # Shorten message for voice
            voice_msg = text
            if "suspicious" in text.lower():
                voice_msg = "Warning: Suspicious behavior detected."
            elif "theft" in text.lower():
                voice_msg = "Alert: Potential theft detected."
            
            self._tts_engine.say(voice_msg)
            self._tts_engine.runAndWait()
        except Exception as e:
            logger.error(f"TTS Error: {e}")

    def _play_sound(self):
        try:
            from playsound import playsound
            playsound(self.sound_file, block=False)
        except Exception:
            print("\a\a\a")   # terminal bell fallback

    def _check_sound(self) -> bool:
        if not os.path.exists(self.sound_file):
            return False
        try:
            import playsound
            return True
        except ImportError:
            return False
