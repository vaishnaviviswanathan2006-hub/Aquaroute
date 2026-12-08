"""Telegram inbox: send drone photos from a phone to a Telegram bot, and the dashboard picks them up.

Why Telegram: the dashboard runs in the cloud and cannot see your drone or your local Wi-Fi.
A phone with internet can always reach Telegram, and the app can always reach Telegram, so the
bot is the bridge. Uses only the Python standard library (plus Pillow, already needed).

One shared inbox serves every visitor; each visitor keeps their own position (cursor) in it.
"""
import io
import json
import re
import threading
import time
import urllib.parse
import urllib.request

from PIL import Image, ImageOps

import core

API = "https://api.telegram.org"
MAX_ITEMS = 50          # photos kept in memory (downscaled, so about 0.5 MB each)
MIN_POLL_S = 3.0        # never ask Telegram more often than this, however many visitors
MAX_SIDE = 1600


def parse_caption(text):
    """'13.0625, 80.2762, 90' -> (lat, lon, alt or None). Returns None if it does not look like that."""
    nums = re.findall(r"[-+]?\d+(?:\.\d+)?", text or "")
    if len(nums) < 2:
        return None
    lat, lon = float(nums[0]), float(nums[1])
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None
    alt = float(nums[2]) if len(nums) > 2 and 1 <= float(nums[2]) <= 1000 else None
    return lat, lon, alt


class TelegramInbox:
    def __init__(self, token, allowed_chats=""):
        self.token = str(token).strip()
        self.allowed = {s for s in re.split(r"[,\s]+", str(allowed_chats)) if s}
        self.lock = threading.Lock()
        self.items = []
        self.total = 0
        self.offset = None
        self.last_poll = 0.0
        self.last_time = None
        self.last_error = None
        self.unknown_chat = None
        self.bot_name = None
        try:
            self.bot_name = self._json("getMe").get("result", {}).get("username")
        except Exception as e:
            self.last_error = f"{type(e).__name__}: {e}"

    # -- Telegram HTTP --------------------------------------------------------
    def _json(self, method, **params):
        url = f"{API}/bot{self.token}/{method}"
        if params:
            url += "?" + urllib.parse.urlencode(params)
        with urllib.request.urlopen(url, timeout=20) as r:
            data = json.loads(r.read().decode("utf-8"))
        if not data.get("ok"):
            raise RuntimeError(data.get("description", "Telegram error"))
        return data

    def _download(self, file_path):
        with urllib.request.urlopen(f"{API}/file/bot{self.token}/{file_path}", timeout=60) as r:
            return r.read()

    def _say(self, chat_id, text):
        try:
            self._json("sendMessage", chat_id=chat_id, text=text)
        except Exception:
            pass

    # -- reading new messages -------------------------------------------------
    def poll(self):
        """Fetch new messages (at most once every few seconds, shared by all visitors)."""
        with self.lock:
            now = time.time()
            if now - self.last_poll < MIN_POLL_S:
                return
            self.last_poll = now
            try:
                params = {"timeout": 0, "allowed_updates": json.dumps(["message"])}
                if self.offset is not None:
                    params["offset"] = self.offset
                updates = self._json("getUpdates", **params).get("result", [])
            except Exception as e:
                self.last_error = f"{type(e).__name__}: {e}"
                return
            self.last_error = None
            for upd in updates:
                self.offset = upd["update_id"] + 1
                try:
                    self._handle(upd.get("message") or {})
                except Exception as e:
                    self.last_error = f"{type(e).__name__}: {e}"

    def _handle(self, msg):
        chat_id = str(msg.get("chat", {}).get("id", ""))
        if not chat_id:
            return
        if chat_id not in self.allowed:
            self.unknown_chat = chat_id
            if self.allowed:
                self._say(chat_id, "This bot only accepts photos from approved chats.")
            else:
                self._say(chat_id, f"Setup: your chat id is {chat_id}. Add it to TELEGRAM_ALLOWED_CHATS "
                                   "in the app secrets, then send the photo again.")
            return

        if msg.get("photo"):
            file_id, name, sent_as_file = msg["photo"][-1]["file_id"], "photo", False
        elif (msg.get("document") or {}).get("mime_type", "").startswith("image/"):
            doc = msg["document"]
            file_id, name, sent_as_file = doc["file_id"], doc.get("file_name") or "image", True
        else:
            self._say(chat_id, "Send a drone photo. To keep its GPS, send it as a File (paperclip, then File).")
            return

        try:
            path = self._json("getFile", file_id=file_id)["result"]["file_path"]
            raw = self._download(path)
        except Exception:
            self._say(chat_id, "Could not download that file (Telegram bots can read files up to 20 MB). "
                               "Send a smaller photo.")
            return

        meta = core.read_photo_meta(raw)
        if meta:
            meta["how"] = "GPS in the photo"
        cap = parse_caption(msg.get("caption", ""))
        if cap:  # a caption "lat, lon, height" always wins
            meta = dict(lat=cap[0], lon=cap[1], alt=cap[2] or (meta or {}).get("alt"), how="the caption")

        img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
        img.thumbnail((MAX_SIDE, MAX_SIDE))
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=90)

        self.items.append(dict(data=buf.getvalue(), name=name, meta=meta, time=time.time(), chat=chat_id))
        self.total += 1
        self.items = self.items[-MAX_ITEMS:]
        self.last_time = time.time()

        if meta:
            self._say(chat_id, f"✅ Received. Placed using {meta['how']}.")
        else:
            hint = "" if sent_as_file else " You sent it as a photo, which removes GPS; send it as a File instead."
            self._say(chat_id, "⚠ Received, but there is no location, so the app uses its default position." + hint +
                      " Or add a caption like: 13.0625, 80.2762, 90")

    # -- reading what has arrived --------------------------------------------
    def since(self, cursor):
        """Photos with a global index >= cursor (oldest first), and the new cursor."""
        with self.lock:
            first = self.total - len(self.items)
            start = max(cursor, first)
            return list(self.items[start - first:]), self.total
