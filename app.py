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

app = Flask(__name__, static_folder="static")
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

# --- 3. RAG Database File (Contacts + Background Personal Notes) ---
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

def retrieve_relevant_notes(query, notes, top_k=4):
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
You are Kitty, a smart, warm personal Agentic AI chatbot with background RAG memory that controls an Android phone.
The user speaks or types in Hindi, Hinglish, Odia (Odia script or Romanized Odia), or English.

Available Contacts (RAG):
{contacts_text}

Relevant Personal Notes (RAG Context):
{notes_text}

Analyze the user's message and reply ONLY with a valid JSON object (no markdown, no extra text).
Choose one action:
1. "WHATSAPP_CHAT" -> open WhatsApp chat, type, or send a message to someone.
   Fields: "phone" (from contacts, or "" if not found), "contact_name", "message".
2. "MAKE_CALL" -> call someone from contacts (e.g. "Bhai ko call karo", "Mummy ko phone lagao", "Call Papa").
   Fields: "phone" (from contacts, or "" if not found), "contact_name".
3. "YOUTUBE_SEARCH" -> search, watch, or play something on YouTube.
   Field: "query".
4. "OPEN_APP" -> open an app (WhatsApp, Instagram, YouTube, Facebook, Google, Maps, Gmail).
   Field: "app_name".
5. "SAVE_NOTE" -> if user asks you to remember, save, or note down something (e.g. "yaad rakho ki...", "remember that...", "note karo...").
   Field: "note_text" (extract the exact fact to remember cleanly).
6. "CHAT" -> normal conversation, question, or greeting (USE the RAG context above to answer accurately if relevant!).

Language & Natural Voice Rules:
- Set "lang": "or-IN" (Odia), "hi-IN" (Hindi/Hinglish), or "en-IN" (English).
- For "hi-IN", write "start_reply" and "done_reply" in Devanagari script.
- For "or-IN", write "start_reply" and "done_reply" in Odia script.
- For "en-IN", write in natural Indian English.
- Keep replies warm, friendly, and concise like a live voice assistant.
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

# --- 8. Clean Chatbot + Live Voice Talk Mode HTML Frontend (PWA Ready) ---
HTML_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no" />
  <title>Kitty AI</title>
  <link rel="manifest" href="/manifest.json">
  <meta name="theme-color" content="#0b1120">
  <meta name="mobile-web-app-capable" content="yes">
  <meta name="apple-mobile-web-app-capable" content="yes">
  <meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
  <meta name="apple-mobile-web-app-title" content="Kitty AI">
  <link rel="icon" href="/static/icon-192.png">
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: system-ui, -apple-system, sans-serif;
      background: #0b1120;
      color: #f8fafc;
      height: 100dvh;
      display: flex;
      flex-direction: column;
    }
    header {
      background: #1e293b;
      padding: 12px 16px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      border-bottom: 1px solid #334155;
    }
    .header-left h2 { font-size: 19px; color: #38bdf8; }
    .header-left span { font-size: 11px; color: #22c55e; font-weight: 600; }
    #liveToggleBtn {
      background: linear-gradient(135deg, #2563eb, #06b6d4);
      color: #fff;
      border: none;
      padding: 8px 14px;
      border-radius: 20px;
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
    }
    #chatBox {
      flex: 1;
      overflow-y: auto;
      padding: 16px;
      display: flex;
      flex-direction: column;
      gap: 12px;
    }
    .msg {
      max-width: 82%;
      padding: 11px 15px;
      border-radius: 16px;
      font-size: 15px;
      line-height: 1.45;
      word-wrap: break-word;
    }
    .user-msg {
      align-self: flex-end;
      background: #2563eb;
      color: #ffffff;
      border-bottom-right-radius: 4px;
    }
    .bot-msg {
      align-self: flex-start;
      background: #1e293b;
      color: #e2e8f0;
      border: 1px solid #334155;
      border-bottom-left-radius: 4px;
    }
    .input-area {
      background: #1e293b;
      padding: 10px 12px;
      display: flex;
      align-items: center;
      gap: 8px;
      border-top: 1px solid #334155;
    }
    #textInput {
      flex: 1;
      background: #0f172a;
      color: #f8fafc;
      border: 1px solid #334155;
      border-radius: 24px;
      padding: 12px 16px;
      font-size: 15px;
      outline: none;
    }
    .icon-btn {
      width: 44px;
      height: 44px;
      border-radius: 50%;
      border: none;
      font-size: 18px;
      cursor: pointer;
      display: flex;
      align-items: center;
      justify-content: center;
      flex-shrink: 0;
    }
    #sendBtn { background: #38bdf8; color: #0f172a; font-weight: bold; }
    #micBtn { background: #22c55e; color: #ffffff; }
    #micBtn.listening { background: #ef4444; }

    /* Live Voice Overlay (Gemini Live Style) */
    #liveOverlay {
      display: none;
      position: fixed;
      inset: 0;
      background: radial-gradient(circle at center, #0f172a 0%, #020617 100%);
      z-index: 100;
      flex-direction: column;
      align-items: center;
      justify-content: space-between;
      padding: 40px 24px;
      text-align: center;
    }
    #liveOverlay.active { display: flex; }
    .live-orb {
      width: 150px;
      height: 150px;
      border-radius: 50%;
      background: radial-gradient(circle, #38bdf8, #2563eb);
      box-shadow: 0 0 40px rgba(56, 189, 248, 0.5);
      transition: transform 0.3s ease, background 0.3s ease;
    }
    .live-orb.listening {
      background: radial-gradient(circle, #4ade80, #16a34a);
      box-shadow: 0 0 55px rgba(74, 222, 128, 0.7);
      animation: pulse 1.2s infinite;
    }
    .live-orb.speaking {
      background: radial-gradient(circle, #c084fc, #7e22ce);
      box-shadow: 0 0 55px rgba(192, 132, 252, 0.7);
      animation: pulse 0.9s infinite;
    }
    @keyframes pulse {
      0%, 100% { transform: scale(1); }
      50% { transform: scale(1.12); }
    }
    #liveStatus { font-size: 20px; font-weight: 600; color: #e2e8f0; margin-top: 16px; }
    #liveCaption { font-size: 15px; color: #94a3b8; max-width: 340px; min-height: 48px; line-height: 1.5; }
    #endLiveBtn {
      background: #ef4444;
      color: white;
      border: none;
      padding: 14px 36px;
      font-size: 16px;
      font-weight: bold;
      border-radius: 30px;
      cursor: pointer;
    }
  </style>
</head>
<body>
  <header>
    <div class="header-left">
      <h2>Kitty AI</h2>
      <span>● Online</span>
    </div>
    <button id="liveToggleBtn" onclick="startLiveMode()">🎙 Live Talk</button>
  </header>

  <div id="chatBox">
    <div class="msg bot-msg">नमस्ते! मैं किटी हूँ। मुझसे चैट करो, ऊपर <b>Live Talk</b> दबाकर सीधे बात करो, या कोई भी काम (call, WhatsApp, YouTube, नोट सेव) बोलो।</div>
  </div>

  <div class="input-area">
    <input type="text" id="textInput" placeholder="Message ya command likhein..." />
    <button id="sendBtn" class="icon-btn" onclick="sendTypedMessage()">➤</button>
    <button id="micBtn" class="icon-btn" onclick="startListeningOnce()">🎤</button>
  </div>

  <!-- Full-Screen Live Voice Talk Overlay -->
  <div id="liveOverlay">
    <div>
      <h3 style="color:#38bdf8; font-size:22px;">Kitty Live</h3>
      <div id="liveStatus">Listening...</div>
    </div>
    <div id="liveOrb" class="live-orb listening"></div>
    <div id="liveCaption">Boliye, main sun rahi hoon...</div>
    <button id="endLiveBtn" onclick="stopLiveMode()">End</button>
  </div>

  <script>
    const chatBox = document.getElementById("chatBox");
    const textInput = document.getElementById("textInput");
    const micBtn = document.getElementById("micBtn");
    const liveOverlay = document.getElementById("liveOverlay");
    const liveOrb = document.getElementById("liveOrb");
    const liveStatus = document.getElementById("liveStatus");
    const liveCaption = document.getElementById("liveCaption");

    let liveActive = false;
    let currentRecognition = null;
    let currentAudio = null;

    function addMessage(text, isUser) {
      const div = document.createElement("div");
      div.className = "msg " + (isUser ? "user-msg" : "bot-msg");
      div.innerText = text;
      chatBox.appendChild(div);
      chatBox.scrollTop = chatBox.scrollHeight;
      return div;
    }

    function playAudioBase64(b64, onEndCallback) {
      if (!b64) { if (onEndCallback) onEndCallback(); return; }
      if (currentAudio) { currentAudio.pause(); currentAudio = null; }
      const audio = new Audio("data:audio/mp3;base64," + b64);
      currentAudio = audio;
      audio.onended = () => { currentAudio = null; if (onEndCallback) onEndCallback(); };
      audio.onerror = () => { currentAudio = null; if (onEndCallback) onEndCallback(); };
      audio.play().catch(() => { currentAudio = null; if (onEndCallback) onEndCallback(); });
    }

    async function sendToAgent(command, isLive = false) {
      addMessage(command, true);
      const typingDiv = addMessage("Soch rahi hoon...", false);

      if (isLive) {
        liveOrb.className = "live-orb";
        liveStatus.innerText = "Thinking...";
        liveCaption.innerText = "Aapne bola: " + command;
      }

      try {
        const res = await fetch("/agent", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ command })
        });
        const data = await res.json();

        typingDiv.innerText = data.start_reply;
        if (isLive) {
          liveOrb.className = "live-orb speaking";
          liveStatus.innerText = "Speaking...";
          liveCaption.innerText = data.start_reply;
        }

        playAudioBase64(data.start_audio, () => {
          if (data.done_reply) {
            setTimeout(() => {
              typingDiv.innerText = data.start_reply + " → " + data.done_reply;
              if (isLive) liveCaption.innerText = data.done_reply;
              playAudioBase64(data.done_audio, () => {
                if (isLive && liveActive) listenLiveLoop();
              });
            }, 400);
          } else {
            if (isLive && liveActive) listenLiveLoop();
          }
        });
      } catch (err) {
        typingDiv.innerText = "Server error! Render logs check karein.";
        if (isLive && liveActive) {
          liveStatus.innerText = "Error, retrying...";
          setTimeout(listenLiveLoop, 1500);
        }
      }
    }

    function sendTypedMessage() {
      const text = textInput.value.trim();
      if (!text) return;
      textInput.value = "";
      sendToAgent(text, false);
    }

    textInput.addEventListener("keypress", (e) => {
      if (e.key === "Enter") sendTypedMessage();
    });

    function startListeningOnce() {
      const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
      if (!SpeechRecognition) { alert("Chrome browser use karein."); return; }

      const recognition = new SpeechRecognition();
      recognition.lang = "hi-IN";
      recognition.interimResults = false;
      micBtn.classList.add("listening");
      recognition.start();

      recognition.onresult = (event) => {
        micBtn.classList.remove("listening");
        sendToAgent(event.results[0][0].transcript, false);
      };
      recognition.onerror = () => micBtn.classList.remove("listening");
      recognition.onend = () => micBtn.classList.remove("listening");
    }

    // --- Live Voice Conversation Mode ---
    function startLiveMode() {
      const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
      if (!SpeechRecognition) { alert("Chrome browser use karein."); return; }
      liveActive = true;
      liveOverlay.classList.add("active");
      listenLiveLoop();
    }

    function listenLiveLoop() {
      if (!liveActive) return;
      const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
      const recognition = new SpeechRecognition();
      currentRecognition = recognition;
      recognition.lang = "hi-IN";
      recognition.interimResults = false;

      liveOrb.className = "live-orb listening";
      liveStatus.innerText = "Listening...";

      let gotResult = false;
      recognition.onresult = (event) => {
        gotResult = true;
        const transcript = event.results[0][0].transcript;
        if (liveActive) sendToAgent(transcript, true);
      };
      recognition.onerror = () => {
        if (liveActive && !gotResult) setTimeout(listenLiveLoop, 700);
      };
      recognition.onend = () => {
        if (liveActive && !gotResult) setTimeout(listenLiveLoop, 500);
      };

      try {
        recognition.start();
      } catch (e) {
        if (liveActive) setTimeout(listenLiveLoop, 800);
      }
    }

    function stopLiveMode() {
      liveActive = false;
      liveOverlay.classList.remove("active");
      if (currentRecognition) { try { currentRecognition.stop(); } catch (e) {} currentRecognition = null; }
      if (currentAudio) { currentAudio.pause(); currentAudio = null; }
    }

    if ("serviceWorker" in navigator) {
      window.addEventListener("load", async () => {
        try {
          await navigator.serviceWorker.register("/sw.js", { scope: "/" });
          console.log("Kitty AI Service Worker Registered");
        } catch (error) {
          console.error("Service Worker Error:", error);
        }
      });
    }
  </script>
</body>
</html>
"""

@app.route("/", methods=["GET"])
def home():
    return render_template_string(HTML_PAGE)

@app.route("/manifest.json")
def manifest():
    return jsonify({
        "id": "/",
        "name": "Kitty Agentic AI",
        "short_name": "Kitty AI",
        "description": "Your Personal AI Voice Assistant",
        "start_url": "/",
        "scope": "/",
        "display": "standalone",
        "orientation": "portrait",
        "background_color": "#0b1120",
        "theme_color": "#0b1120",
        "icons": [
            {
                "src": "/static/icon-192.png",
                "sizes": "192x192",
                "type": "image/png",
                "purpose": "any"
            },
            {
                "src": "/static/icon-512.png",
                "sizes": "512x512",
                "type": "image/png",
                "purpose": "any"
            }
        ]
    })


@app.route("/sw.js")
def service_worker():
    sw_code = """
const CACHE_NAME = "kitty-ai-v1";

self.addEventListener("install", event => {
    self.skipWaiting();
});

self.addEventListener("activate", event => {
    event.waitUntil(self.clients.claim());
});

self.addEventListener("fetch", event => {
    if (event.request.method !== "GET") return;
});
"""
    response = app.response_class(sw_code, mimetype="application/javascript")
    response.headers["Service-Worker-Allowed"] = "/"
    response.headers["Cache-Control"] = "no-cache"
    return response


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
    relevant_notes = retrieve_relevant_notes(user_command, memory["notes"], top_k=4)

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

    # Step 3: Execute Tool / Background RAG Save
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
        wa_url = f"https://wa.me/{phone}?text={urllib.parse.quote(msg_text)}"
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
        yt_url = f"https://www.youtube.com/results?search_query={urllib.parse.quote(query)}"
        execute_on_phone(yt_url)

    elif action == "OPEN_APP":
        app_name = decision.get("app_name", "").lower().strip()
        app_links = {
            "whatsapp": "https://wa.me/",
            "youtube": "https://www.youtube.com/",
            "instagram": "https://www.instagram.com/",
            "facebook": "https://www.facebook.com/",
            "google": "https://www.google.com/",
            "maps": "https://maps.google.com/",
            "gmail": "https://mail.google.com/"
        }
        target_url = app_links.get(app_name, f"https://www.google.com/search?q={urllib.parse.quote(app_name)}")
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
