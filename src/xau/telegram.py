"""Send signals to Telegram. Settings live in telegram.env (git-ignored, never committed):

    TELEGRAM_TOKEN=123456:ABC...
    TELEGRAM_CHAT_ID=987654321

    python -m xau.telegram setup   # finds your chat id after you send /start to the bot, writes it to telegram.env
    python -m xau.telegram test    # sends a test message
"""
from __future__ import annotations

import sys
from pathlib import Path

import requests

CFG = Path(__file__).resolve().parents[2] / "telegram.env"


def _cfg() -> dict:
    if not CFG.exists():
        return {}
    out = {}
    for line in CFG.read_text().splitlines():
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def enabled() -> bool:
    c = _cfg()
    return bool(c.get("TELEGRAM_TOKEN") and c.get("TELEGRAM_CHAT_ID"))


def send(text: str, photo: str | None = None) -> bool:
    c = _cfg()
    tok, chat = c.get("TELEGRAM_TOKEN"), c.get("TELEGRAM_CHAT_ID")
    if not (tok and chat):
        return False
    base = f"https://api.telegram.org/bot{tok}"
    for _ in range(3):
        try:
            if photo and Path(photo).exists():
                with open(photo, "rb") as f:
                    r = requests.post(f"{base}/sendPhoto", data={"chat_id": chat, "caption": text[:1000]},
                                      files={"photo": f}, timeout=30)
            else:
                r = requests.post(f"{base}/sendMessage", data={"chat_id": chat, "text": text}, timeout=30)
            if r.ok:
                return True
            print("telegram error", r.status_code, r.text[:200])
        except requests.RequestException as e:
            print("telegram error", e)
    return False


def setup() -> None:
    c = _cfg()
    tok = c.get("TELEGRAM_TOKEN")
    if not tok:
        print(f"Chưa có token. Mở file {CFG} và thêm dòng TELEGRAM_TOKEN=<token BotFather đưa>.")
        return
    r = requests.get(f"https://api.telegram.org/bot{tok}/getUpdates", timeout=30).json()
    chats = [u["message"]["chat"] for u in r.get("result", []) if "message" in u]
    if not chats:
        print("Chưa thấy tin nhắn. Mở bot trên Telegram, bấm Start (hoặc gửi /start), rồi chạy lại lệnh này.")
        return
    chat = chats[-1]
    lines = [l for l in CFG.read_text().splitlines() if not l.startswith("TELEGRAM_CHAT_ID")]
    lines.append(f"TELEGRAM_CHAT_ID={chat['id']}")
    CFG.write_text("\n".join(lines) + "\n")
    print("Đã lưu chat id của", chat.get("first_name") or chat.get("title") or chat["id"])
    print("Gửi thử:", send("✅ Bot tín hiệu XAUUSD đã kết nối. Khi có lệnh mới, bot sẽ gửi giá vào, SL, TP và ảnh chart."))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "test"
    if cmd == "setup":
        setup()
    else:
        print(send("Tin nhắn thử từ công cụ tín hiệu XAUUSD."))
