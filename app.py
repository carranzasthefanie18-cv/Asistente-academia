import os
from urllib.parse import urlparse
from flask import Flask, request, jsonify, render_template_string
from openai import AzureOpenAI

app = Flask(__name__)

RAW_EP = os.getenv("AZURE_PROJECT_ENDPOINT", "").strip()
parsed = urlparse(RAW_EP)
BASE_EP = f"{parsed.scheme}://{parsed.netloc}/" if parsed.scheme and parsed.netloc else ""

API_KEY = os.getenv("AZURE_API_KEY", "").strip()
DEPLOYMENT = os.getenv("AZURE_MODEL_DEPLOYMENT", "gpt-4o").strip()

SYS_PROMPT = (
    "Eres Asistente Academia Esparta, el orientador virtual oficial para "
    "postulantes de la Academia Militar. Responde de forma clara, directa y util."
)

HTML = """
<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Asistente Academia Esparta</title>
  <style>
    body { font-family: Arial, sans-serif; background: #0f172a; color: #f8fafc; margin: 0; padding: 16px; }
    .box { max-width: 600px; margin: auto; background: #1e293b; border-radius: 12px; padding: 16px; }
    h2 { margin-top: 0; color: #38bdf8; }
    #chat { height: 360px; overflow-y: auto; border: 1px solid #334155; padding: 12px; border-radius: 8px; margin-bottom: 12px; background: #0f172a; }
    .msg { margin-bottom: 10px; line-height: 1.4; }
    .user { color: #a5f3fc; }
    .bot { color: #e2e8f0; }
    form { display: flex; gap: 8px; }
    input { flex: 1; padding: 10px; border-radius: 8px; border: 1px solid #475569; background: #0f172a; color: white; }
    button { padding: 10px 16px; border: none; border-radius: 8px; background: #0284c7; color: white; font-weight: bold; }
  </style>
</head>
<body>
  <div class="box">
    <h2>Asistente Academia Esparta</h2>
    <div id="chat"><div class="msg bot"><b>Esparta:</b> Hola, postulante. ¿En qué puedo ayudarte hoy?</div></div>
    <form id="f">
      <input id="txt" placeholder="Escribe tu consulta..." required />
      <button type="submit">Enviar</button>
    </form>
  </div>
  <script>
    const f = document.getElementById('f'), txt = document.getElementById('txt'), chat = document.getElementById('chat');
    f.onsubmit = async (e) => {
      e.preventDefault();
      const q = txt.value.trim();
      if (!q) return;
      chat.innerHTML += `<div class="msg user"><b>Tú:</b> ${q}</div>`;
      txt.value = '';
      chat.scrollTop = chat.scrollHeight;
      const r = await fetch('/api/chat', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({message: q})
      });
      const data = await r.json();
      chat.innerHTML += `<div class="msg bot"><b>Esparta:</b> ${data.reply}</div>`;
      chat.scrollTop = chat.scrollHeight;
    };
  </script>
</body>
</html>
"""

@app.route("/")
def home():
    return render_template_string(HTML)

@app.route("/api/chat", methods=["POST"])
def chat():
    msg = (request.json or {}).get("message", "").strip()
    if not API_KEY or not BASE_EP:
        return jsonify({"reply": "Falta configurar AZURE_PROJECT_ENDPOINT o AZURE_API_KEY en Render."})
    try:
        client = AzureOpenAI(
            azure_endpoint=BASE_EP,
            api_key=API_KEY,
            api_version="2024-10-21",
        )
        resp = client.chat.completions.create(
            model=DEPLOYMENT,
            messages=[
                {"role": "system", "content": SYS_PROMPT},
                {"role": "user", "content": msg},
            ],
        )
        return jsonify({"reply": resp.choices[0].message.content})
    except Exception as e:
        return jsonify({"reply": f"Error de conexión con Azure: {str(e)}"})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))

