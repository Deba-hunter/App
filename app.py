import os
import urllib.parse
import requests
from flask import Flask, request, jsonify, render_template_string
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# --- 1. Aapka MacroDroid Webhook URL ---
MACRODROID_WEBHOOK = os.environ.get(
    "MACRODROID_URL",
    "https://trigger.macrodroid.com/d6a7e687-45c1-4886-99fb-f844f7d08eca/kitty"
)

# --- 2. RAG (Contacts Memory — Apne asli numbers yahan update karein) ---
CONTACTS_RAG = {
    "bhai": "919876543210",
    "bhaina": "919876543210",
    "mummy": "919876543211",
    "maa": "919876543211",
    "papa": "919876543212",
    "preet": "919876543213",
    "tej": "919876543214"
}

def get_contact_number(text):
    t = text.lower()
    for name, number in CONTACTS_RAG.items():
        if name in t:
            return name.title(), number
    return None, None

# --- 3. Auto Language Detection ---
def detect_language(text):
    t = text.lower()
    if any("\u0b00" <= ch <= "\u0b7f" for ch in text) or any(
        w in t for w in ["khola", "bajao", "dekhao", "re ", "mu ", "ku ", "karuchhi", "bhaina", "maa"]
    ):
        return "or-IN"
    if any("\u0900" <= ch <= "\u097f" for ch in text) or any(
        w in t for w in ["kholo", "chalao", "karo", "bhejo", "likho", "ko ", "bhai", "hai", "haan"]
    ):
        return "hi-IN"
    return "en-IN"

# --- 4. ML Intent Classifier ---
def ml_predict_intent(text):
    t = text.lower()
    if any(w in t for w in ["whatsapp", "message", "msg", "type", "bhejo", "likho", "chat", "ମେସେଜ"]):
        return "WHATSAPP_CHAT"
    elif any(w in t for w in ["youtube", "search", "chalao", "ଖୋଜ", "ବଜାଅ", "ଦେଖାଅ", "dekhao", "bajao", "play"]):
        return "YOUTUBE_SEARCH"
    elif any(w in t for w in ["open", "kholo", "khola", "ଖୋଲ"]):
        return "OPEN_APP"
    return "GENERAL_CHAT"

# --- 5. Phone Trigger Function ---
def execute_on_phone(url_to_open):
    try:
        requests.get(MACRODROID_WEBHOOK, params={"value": url_to_open}, timeout=5)
        return True
    except Exception as e:
        print("Phone trigger error:", e)
        return False

# --- 6. HTML Frontend (Isi file ke andar!) ---
HTML_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Kitty AI Agent</title>
  <style>
    body { font-family: sans-serif; background: #0f172a; color: #f8fafc; text-align: center; padding: 30px; }
    button { background: #22c55e; color: white; border: none; padding: 18px 36px; font-size: 20px; border-radius: 50px; cursor: pointer; margin-top: 20px; }
    button.listening { background: #ef4444; }
    #status { margin-top: 25px; font-size: 18px; color: #94a3b8; }
    #reply { margin-top: 15px; font-size: 22px; color: #38bdf8; font-weight: bold; }
  </style>
</head>
<body>
  <h2>🤖 Kitty AI Agent</h2>
  <p>Odia, Hindi, ya English — jo bhasha mein bolna hai seedha bolein!</p>
  <button id="micBtn" onclick="startListening()">🎤 Boliye</button>
  <div id="status">Mic ready...</div>
  <div id="reply"></div>

  <script>
    function speakText(text, langCode, callback) {
      if (!text) { if (callback) callback(); return; }
      const utter = new SpeechSynthesisUtterance(text);
      utter.lang = langCode || "hi-IN";
      utter.rate = 1.0;
      utter.onend = () => { if (callback) callback(); };
      window.speechSynthesis.speak(utter);
    }

    function startListening() {
      const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
      if (!SpeechRecognition) {
        alert("Chrome browser use karein.");
        return;
      }

      const recognition = new SpeechRecognition();
      recognition.lang = "hi-IN";
      recognition.interimResults = false;

      const btn = document.getElementById("micBtn");
      const status = document.getElementById("status");
      const replyBox = document.getElementById("reply");

      btn.classList.add("listening");
      btn.innerText = "Listening...";
      status.innerText = "Sun raha hoon...";

      recognition.start();

      recognition.onresult = async (event) => {
        const command = event.results[0][0].transcript;
        status.innerText = "Aapne bola: " + command;
        btn.classList.remove("listening");
        btn.innerText = "🎤 Boliye";

        try {
          const res = await fetch("/agent", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ command })
          });
          const data = await res.json();

          replyBox.innerText = data.start_reply;
          speakText(data.start_reply, data.lang, () => {
            if (data.done_reply) {
              setTimeout(() => {
                replyBox.innerText = data.start_reply + " → " + data.done_reply;
                speakText(data.done_reply, data.lang);
              }, 800);
            }
          });
        } catch (err) {
          status.innerText = "Server error!";
        }
      };

      recognition.onerror = () => {
        btn.classList.remove("listening");
        btn.innerText = "🎤 Boliye";
        status.innerText = "Aawaz samajh nahi aayi, firse try karein.";
      };
    }
  </script>
</body>
</html>
"""

@app.route("/", methods=["GET"])
def home():
    return render_template_string(HTML_PAGE)

@app.route("/agent", methods=["POST"])
def run_agent():
    data = request.json
    user_command = data.get("command", "").strip()
    lang = detect_language(user_command)
    intent = ml_predict_intent(user_command)

    if intent == "WHATSAPP_CHAT":
        contact_name, phone = get_contact_number(user_command)
        if not phone:
            msg = "Naam samajh nahi aaya, kisko message bhejna hai?" if lang == "hi-IN" else (
                  "Naam bujhi parilini, kahaku message karibi?" if lang == "or-IN" else
                  "I didn't catch the contact name. Who should I message?")
            return jsonify({"lang": lang, "start_reply": msg, "done_reply": "", "action": "ERROR"})

        msg_text = ""
        lower_cmd = user_command.lower()
        for splitter in ["message ", "msg ", "bhejo ", "likho ", "type ", "ku ", "ko ", ":"]:
            if splitter in lower_cmd:
                msg_text = user_command[lower_cmd.rfind(splitter) + len(splitter):].strip()
                break

        encoded_msg = urllib.parse.quote(msg_text)
        wa_url = f"https://wa.me/{phone}?text={encoded_msg}"
        execute_on_phone(wa_url)

        start_msg = f"Haan, mu WhatsApp re {contact_name} nka chat kholuchhi o message type karuchhi." if lang == "or-IN" else (
                    f"Haan, main WhatsApp par {contact_name} ki chat khol raha hoon aur type kar raha hoon." if lang == "hi-IN" else
                    f"Yes, opening {contact_name}'s WhatsApp chat and typing your message.")
        done_msg = "Haan, kari deli!" if lang == "or-IN" else ("Haan, kar diya!" if lang == "hi-IN" else "Done!")
        return jsonify({"lang": lang, "start_reply": start_msg, "done_reply": done_msg, "action": "WHATSAPP_CHAT"})

    elif intent == "YOUTUBE_SEARCH":
        clean_words = ["youtube", "ୟୁଟ୍ୟୁବ୍", "search", "par", "re", "ଖୋଜ", "ବଜାଅ", "ଦେଖାଅ", "dekhao", "chalao", "play"]
        query = user_command.lower()
        for w in clean_words:
            query = query.replace(w, "")
        query = query.strip()
        yt_url = f"https://www.youtube.com/results?search_query={urllib.parse.quote(query)}"
        execute_on_phone(yt_url)

        start_msg = f"Haan, mu YouTube re '{query}' search karuchhi." if lang == "or-IN" else (
                    f"Haan, main YouTube par '{query}' search kar raha hoon." if lang == "hi-IN" else
                    f"Yes, searching '{query}' on YouTube.")
        done_msg = "Haan, kari deli!" if lang == "or-IN" else ("Haan, kar diya!" if lang == "hi-IN" else "Done!")
        return jsonify({"lang": lang, "start_reply": start_msg, "done_reply": done_msg, "action": "YOUTUBE_SEARCH"})

    elif intent == "OPEN_APP":
        clean_words = ["open", "kholo", "khola", "ଖୋଲ", "app", "ଆପ୍", "karo", "do"]
        app_name = user_command.lower()
        for w in clean_words:
            app_name = app_name.replace(w, "")
        app_name = app_name.strip()

        app_links = {
            "whatsapp": "https://wa.me/",
            "youtube": "https://www.youtube.com",
            "instagram": "https://www.instagram.com",
            "facebook": "https://www.facebook.com",
            "google": "https://www.google.com"
        }
        target_url = app_links.get(app_name, f"https://www.google.com/search?q={urllib.parse.quote(app_name)}")
        execute_on_phone(target_url)

        start_msg = f"Haan, mu {app_name.title()} open karuchhi." if lang == "or-IN" else (
                    f"Haan, main {app_name.title()} open kar raha hoon." if lang == "hi-IN" else
                    f"Yes, opening {app_name.title()}.")
        done_msg = "Haan, kholi deli!" if lang == "or-IN" else ("Haan, kar diya!" if lang == "hi-IN" else "Done!")
        return jsonify({"lang": lang, "start_reply": start_msg, "done_reply": done_msg, "action": "OPEN_APP"})

    return jsonify({"lang": lang, "start_reply": f"Aapne kaha: {user_command}", "done_reply": "", "action": "CHAT"})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
