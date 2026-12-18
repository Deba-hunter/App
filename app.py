import os
import json
import re
import base64
import asyncio
import urllib.parse
import requests
import edge_tts
from flask import Flask, request, jsonify, render_template_string
from flask_cors import CORS
from langchain_groq import ChatGroq

app = Flask(__name__)
CORS(app)

# --- 1. Aapka MacroDroid Webhook URL ---
MACRODROID_WEBHOOK = os.environ.get(
    "MACRODROID_URL",
    "https://trigger.macrodroid.com/d6a7e687-45c1-4886-99fb-f844f7d08eca/kitty"
)

# --- 2. Groq API Key & ChatGroq LLM ---
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")

llm = None
if GROQ_API_KEY:
    llm = ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0.7,
        groq_api_key=GROQ_API_KEY
    )

# --- 3. RAG Database File (Contacts + Personal Notes) ---
MEMORY_FILE = "kitty_rag_memory.json"

DEFAULT_CONTACTS = {
    "bhai": "919876543210",
    "bhaina": "919876543210",
    "mummy": "919876543211",
    "maa": "919876543211",
    "papa": "919876543212",
    "preet": "919876543213",
    "tej": "919876543214",
    "debasish": "916370839863"
}

DEFAULT_NOTES = [
    "Mera naam Debasish Dash hai aur main Odisha mein rehta hoon.",
    "Maine BSc Botany kiya hai aur abhi Python aur AI projects bana raha hoon.",
    "Bhai ko WhatsApp message ya call karne ke liye MacroDroid webhook ka use hota hai."
]

def load_rag_memory():
    if os.path.exists(MEMORY_FILE):
        try:
            with open(MEMORY_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {"contacts": DEFAULT_CONTACTS, "notes": DEFAULT_NOTES}

def save_rag_memory(memory):
    try:
        with open(MEMORY_FILE, "w", encoding="utf-8") as f:
            json.dump(memory, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print("Save Memory Error:", e)

def retrieve_relevant_notes(query, notes, top_k=3):
    if not notes:
        return []
    query_words = set(re.findall(r'\w+', query.lower()))
    scored = []
    for note in notes:
        note_words = set(re.findall(r'\w+', note.lower()))
        score = len(query_words & note_words)
        scored.append((score, note))
    scored.sort(key=lambda x: x[0], reverse=True)
    relevant = [n for s, n in scored[:top_k] if s > 0]
    return relevant if relevant else notes[-top_k:]

# --- 4. Natural Neural Voices (Hindi, Odia, Indian English) ---
VOICE_MAP = {
    "hi-IN": "hi-IN-SwaraNeural",
    "or-IN": "or-IN-SubhasiniNeural",
    "en-IN": "en-IN-NeerjaNeural"
}

async def _generate_tts_bytes(text, lang_code):
    voice = VOICE_MAP.get(lang_code, "hi-IN-SwaraNeural")
    communicate = edge_tts.Communicate(text, voice)
    audio_bytes = b""
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            audio_bytes += chunk["data"]
    return audio_bytes

def text_to_speech_base64(text, lang_code):
    if not text:
        return ""
    try:
        audio_bytes = asyncio.run(_generate_tts_bytes(text, lang_code))
        return base64.b64encode(audio_bytes).decode("utf-8")
    except Exception as e:
        print("TTS Error:", e)
        return ""

# --- 5. Phone Trigger Function (MacroDroid Webhook) ---
def execute_on_phone(url_to_open):
    try:
        requests.get(MACRODROID_WEBHOOK, params={"value": url_to_open}, timeout=5)
        return True
    except Exception as e:
        print("MacroDroid Error:", e)
        return False

# --- 6. Safe JSON Parser ---
def parse_json_safely(raw_text):
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except Exception:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise

# --- 7. ChatGroq Agentic AI Brain (RAG + Tool Calling JSON) ---
def ask_groq_agent(user_command, contacts, retrieved_notes):
    if not llm:
        return None

    contacts_text = json.dumps(contacts, ensure_ascii=False)
    notes_text = "\n".join(f"- {n}" for n in retrieved_notes)

    system_prompt = f"""
You are Kitty, a smart, warm personal Agentic AI with RAG memory that controls an Android phone.
The user speaks in Hindi, Hinglish, Odia (Odia script or Romanized Odia), or English.

Available Contacts (RAG):
{contacts_text}

Relevant Personal Notes (RAG Context):
{notes_text}

Analyze the user's command and reply ONLY with a valid JSON object (no markdown, no extra text).
Choose one action:
1. "WHATSAPP_CHAT" -> open WhatsApp chat, type, or send a message to someone.
   Fields: "phone" (from contacts, or "" if not found), "contact_name", "message".
2. "MAKE_CALL" -> call someone from contacts (e.g. "Bhai ko call karo", "Mummy ko phone lagao", "Call Papa").
   Fields: "phone" (from contacts, or "" if not found), "contact_name".
3. "YOUTUBE_SEARCH" -> search, watch, or play something on YouTube.
   Field: "query".
4. "OPEN_APP" -> open an app (WhatsApp, Instagram, YouTube, Facebook, Google, Maps, Gmail).
   Field: "app_name".
5. "SAVE_NOTE" -> if user asks you to remember, save, or note down something (e.g. "yaad rakho ki...").
   Field: "note_text".
6. "CHAT" -> normal question or greeting (USE the RAG context above to answer accurately if relevant!).

Language & Natural Voice Rules:
- Set "lang": "or-IN" (Odia), "hi-IN" (Hindi/Hinglish), or "en-IN" (English).
- For "hi-IN", write "start_reply" and "done_reply" in Devanagari script.
- For "or-IN", write "start_reply" and "done_reply" in Odia script.
- For "en-IN", write in natural Indian English.
- For "CHAT" and "SAVE_NOTE", leave "done_reply" empty "".

Required JSON format:
{{
  "action": "WHATSAPP_CHAT|MAKE_CALL|YOUTUBE_SEARCH|OPEN_APP|SAVE_NOTE|CHAT",
  "lang": "hi-IN|or-IN|en-IN",
  "contact_name": "",
  "phone": "",
  "message": "",
  "query": "",
  "app_name": "",
  "note_text": "",
  "start_reply": "",
  "done_reply": ""
}}
"""

    try:
        response = llm.invoke([
            ("system", system_prompt),
            ("human", user_command)
        ])
        return parse_json_safely(response.content)
    except Exception as e:
        print("ChatGroq LLM Error:", e)
        return None

# --- 8. HTML Frontend (Voice Mic + RAG Note Saver) ---
HTML_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Kitty Agentic AI (RAG)</title>
  <style>
    * { box-sizing: border-box; }
    body {
      font-family: system-ui, -apple-system, sans-serif;
      background: #0b1120;
      color: #f8fafc;
      text-align: center;
      padding: 20px 14px;
      margin: 0;
    }
    .card {
      max-width: 420px;
      margin: 0 auto 16px auto;
      background: #1e293b;
      padding: 22px 18px;
      border-radius: 20px;
      box-shadow: 0 10px 30px rgba(0,0,0,0.4);
    }
    h2, h3 { margin-top: 0; color: #38bdf8; }
    p { color: #cbd5e1; font-size: 13px; line-height: 1.5; }
    button {
      background: #22c55e;
      color: white;
      border: none;
      padding: 15px 28px;
      font-size: 18px;
      font-weight: bold;
      border-radius: 50px;
      cursor: pointer;
      margin-top: 10px;
      width: 100%;
    }
    button.listening { background: #ef4444; }
    button.secondary { background: #3b82f6; padding: 12px; font-size: 15px; border-radius: 12px; }
    input {
      width: 100%;
      padding: 10px;
      border-radius: 10px;
      border: 1px solid #334155;
      background: #0f172a;
      color: #f8fafc;
      margin-top: 8px;
      font-size: 14px;
    }
    #status { margin-top: 16px; font-size: 14px; color: #94a3b8; }
    #reply { margin-top: 12px; font-size: 17px; color: #38bdf8; font-weight: 600; min-height: 24px; }
  </style>
</head>
<body>
  <div class="card">
    <h2>Kitty Agentic AI (RAG)</h2>
    <p>Odia, Hindi, ya English — bol kar call lagayein, WhatsApp karein, app kholein, ya notes poochein!</p>
    <button id="micBtn" onclick="startListening()">🎤 Boliye</button>
    <div id="status">Mic ready...</div>
    <div id="reply"></div>
  </div>

  <div class="card">
    <h3>🧠 Add to RAG Memory</h3>
    <p>Koi bhi note save karein (ya seedha mic mein bolein: <i>"yaad rakho ki..."</i>)</p>
    <input type="text" id="noteInput" placeholder="Jaise: Mera bike number OD-02-AB-1234 hai" />
    <button class="secondary" onclick="saveNote()">Save Note</button>
    <div id="noteStatus" style="margin-top:8px; font-size:13px; color:#22c55e;"></div>
  </div>

  <script>
    function playAudioBase64(b64, onEndCallback) {
      if (!b64) { if (onEndCallback) onEndCallback(); return; }
      const audio = new Audio("data:audio/mp3;base64," + b64);
      audio.onended = () => { if (onEndCallback) onEndCallback(); };
      audio.onerror = () => { if (onEndCallback) onEndCallback(); };
      audio.play().catch(() => { if (onEndCallback) onEndCallback(); });
    }

    async function saveNote() {
      const input = document.getElementById("noteInput");
      const text = input.value.trim();
      if (!text) return;
      const res = await fetch("/add_note", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ note: text })
      });
      const data = await res.json();
      document.getElementById("noteStatus").innerText = data.message || "Saved!";
      input.value = "";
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
      btn.innerText = "Sun raha hoon...";
      status.innerText = "Boliye...";
      replyBox.innerText = "";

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
          playAudioBase64(data.start_audio, () => {
            if (data.done_reply) {
              setTimeout(() => {
                replyBox.innerText = data.start_reply + " → " + data.done_reply;
                playAudioBase64(data.done_audio);
              }, 600);
            }
          });
        } catch (err) {
          status.innerText = "Server error! Check Render logs.";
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

@app.route("/add_note", methods=["POST"])
def add_note():
    data = request.json or {}
    note = data.get("note", "").strip()
    if not note:
        return jsonify({"message": "Note khaali hai!"}), 400
    memory = load_rag_memory()
    memory["notes"].append(note)
    save_rag_memory(memory)
    return jsonify({"message": "RAG Memory mein save ho gaya!"})

@app.route("/agent", methods=["POST"])
def run_agent():
    data = request.json or {}
    user_command = data.get("command", "").strip()
    if not user_command:
        reply = "आपने कुछ बोला नहीं।"
        return jsonify({
            "lang": "hi-IN",
            "start_reply": reply,
            "done_reply": "",
            "start_audio": text_to_speech_base64(reply, "hi-IN"),
            "done_audio": "",
            "action": "CHAT"
        })

    # Step 1: Retrieve from RAG Memory
    memory = load_rag_memory()
    relevant_notes = retrieve_relevant_notes(user_command, memory["notes"], top_k=3)

    # Step 2: ChatGroq LLM Agent Decision (with RAG context)
    decision = ask_groq_agent(user_command, memory["contacts"], relevant_notes)
    if not decision:
        err_msg = "ग्रोक एपीआई की सेट नहीं है या रिस्पॉन्स नहीं आया।"
        return jsonify({
            "lang": "hi-IN",
            "start_reply": err_msg,
            "done_reply": "",
            "start_audio": text_to_speech_base64(err_msg, "hi-IN"),
            "done_audio": "",
            "action": "ERROR"
        })

    action = decision.get("action", "CHAT")
    lang = decision.get("lang", "hi-IN")
    start_reply = decision.get("start_reply", "हाँ, कर रही हूँ।")
    done_reply = decision.get("done_reply", "")

    # Step 3: Execute Tool / RAG Save
    if action == "SAVE_NOTE":
        note_text = decision.get("note_text", user_command).strip()
        if note_text:
            memory["notes"].append(note_text)
            save_rag_memory(memory)

    elif action == "WHATSAPP_CHAT":
        phone = decision.get("phone", "").strip()
        msg_text = decision.get("message", "").strip()
        if not phone:
            no_num = "यह नाम मेरे कॉन्टैक्ट्स में नहीं मिला।" if lang == "hi-IN" else (
                     "ଏହି ନାମ ମୋ କଣ୍ଟାକ୍ଟସ୍‌ରେ ମିଳିଲା ନାହିଁ।" if lang == "or-IN" else
                     "I couldn't find this contact in memory.")
            return jsonify({
                "lang": lang,
                "start_reply": no_num,
                "done_reply": "",
                "start_audio": text_to_speech_base64(no_num, lang),
                "done_audio": "",
                "action": "ERROR"
            })
        wa_url = f"[https://wa.me/](https://wa.me/){phone}?text={urllib.parse.quote(msg_text)}"
        execute_on_phone(wa_url)

    elif action == "MAKE_CALL":
        phone = decision.get("phone", "").strip()
        if not phone:
            no_num = "यह नाम मेरे कॉन्टैक्ट्स में नहीं मिला।" if lang == "hi-IN" else (
                     "ଏହି ନାମ ମୋ କଣ୍ଟାକ୍ଟସ୍‌ରେ ମିଳିଲା ନାହିଁ।" if lang == "or-IN" else
                     "I couldn't find this contact in memory.")
            return jsonify({
                "lang": lang,
                "start_reply": no_num,
                "done_reply": "",
                "start_audio": text_to_speech_base64(no_num, lang),
                "done_audio": "",
                "action": "ERROR"
            })
        execute_on_phone(f"tel:+{phone}")

    elif action == "YOUTUBE_SEARCH":
        query = decision.get("query", user_command).strip()
        yt_url = f"[https://www.youtube.com/results?search_query=](https://www.youtube.com/results?search_query=){urllib.parse.quote(query)}"
        execute_on_phone(yt_url)

    elif action == "OPEN_APP":
        app_name = decision.get("app_name", "").lower().strip()
        app_links = {
            "whatsapp": "[https://wa.me/](https://wa.me/)",
            "youtube": "[https://www.youtube.com](https://www.youtube.com)",
            "instagram": "[https://www.instagram.com](https://www.instagram.com)",
            "facebook": "[https://www.facebook.com](https://www.facebook.com)",
            "google": "[https://www.google.com](https://www.google.com)",
            "maps": "[https://maps.google.com](https://maps.google.com)",
            "gmail": "[https://mail.google.com](https://mail.google.com)"
        }
        target_url = app_links.get(app_name, f"[https://www.google.com/search?q=](https://www.google.com/search?q=){urllib.parse.quote(app_name)}")
        execute_on_phone(target_url)

    # Step 4: Generate Natural Neural Audio
    start_audio = text_to_speech_base64(start_reply, lang)
    done_audio = text_to_speech_base64(done_reply, lang) if done_reply else ""

    return jsonify({
        "action": action,
        "lang": lang,
        "start_reply": start_reply,
        "done_reply": done_reply,
        "start_audio": start_audio,
        "done_audio": done_audio
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
        
