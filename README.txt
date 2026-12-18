KITTY AI - Render deployment

Files:
- app.py
- requirements.txt
- Procfile
- runtime.txt
- static/icon-192.png
- static/icon-512.png

Deploy:
1. Upload these files/folder to the root of your GitHub repository.
2. In Render, use a Python web service.
3. Build command: pip install -r requirements.txt
4. Start command: gunicorn app:app
5. Add environment variable GROQ_API_KEY with your Groq API key.
6. Optional: add MACRODROID_URL as an environment variable.

Important:
- Do not commit API keys to GitHub.
- Confirm the manifest route /manifest.json and /sw.js return successfully after deployment.
