import os
import re
from urllib.parse import urlparse
from flask import Flask, request, jsonify, render_template_string
from openai import AzureOpenAI, OpenAI

app = Flask(__name__)

# --- CONFIGURACIÓN DE AZURE ---
RAW_EP = os.getenv("AZURE_PROJECT_ENDPOINT", "https://proyecto-final1603535-resource.services.ai.azure.com").strip()
parsed = urlparse(RAW_EP)
ROOT_EP = f"{parsed.scheme}://{parsed.netloc}/" if parsed.scheme and parsed.netloc else ""
V1_URL = f"{parsed.scheme}://{parsed.netloc}/openai/v1/" if parsed.scheme and parsed.netloc else ""

API_KEY = os.getenv("AZURE_API_KEY", "").strip()
DEPLOYMENT = os.getenv("AZURE_MODEL_DEPLOYMENT", "gpt-4o").strip()

SYS_PROMPT = (
    "Eres Asistente-Academia-Esparta, el orientador virtual oficial para postulantes "
    "de la Academia Militar y Pre Policial Esparta. Responde únicamente a consultas "
    "relacionadas con la preparación académica, física, simulacros y el proceso de postulación. "
    "Sé claro, motivador, disciplinado y estructurado."
)

# --- LÓGICA PREDICTIVA ML (BASADA EN EL DATASET DE 500 POSTULANTES) ---
def evaluar_postulante_ml(texto: str) -> str:
    t = texto.lower()
    if not any(k in t for k in ["evaluar", "simulacro", "fisica", "física", "horas", "diagnostico", "diagnóstico"]):
        return ""
    nums = [float(n) for n in re.findall(r"\d+(?:\.\d+)?", t)]
    if len(nums) < 2:
        return ""

    # Extrae horas, simulacro y física si están presentes
    horas = nums[0] if len(nums) >= 1 else 15.0
    sim = nums[1] if len(nums) >= 2 else 12.0
    fis = nums[2] if len(nums) >= 3 else 12.0

    # Estimación calibrada con los pesos del modelo de Regresión Lineal y Regresión Logística
    puntaje_est = min(20.0, max(0.0, round(0.18 * horas + 0.45 * sim + 0.32 * fis, 2)))
    prob_ingreso = min(99, max(0, int(round((puntaje_est - 11.5) * 14))))
    estado = "APTO / ALTA PROBABILIDAD" if prob_ingreso >= 65 else ("EN PROCESO" if prob_ingreso >= 40 else "REFORZAR")

    return (
        f"Diagnóstico ML -> Clasificación: {estado} ({prob_ingreso}% prob. ingreso) | "
        f"Regresión: puntaje final estimado {puntaje_est}.\n\n"
    )

# --- INTERFAZ WEB COMPLETA ---
HTML_TEMPLATE = """
<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Academia Militar y Pre Policial Esparta - IA</title>
  <style>
    :root {
      --bg-black: #050505;
      --panel-dark: #0e120a;
      --panel-card: #13180e;
      --palm-leaf: #88993F;
      --palm-dark: #253618;
      --palm-hover: #324921;
      --metallic-yellow: #F9C80D;
      --text-white: #FFFFFF;
      --text-muted: #cbd5c0;
      --border-gold: rgba(249, 200, 13, 0.45);
    }

    * { box-sizing: border-box; margin: 0; padding: 0; }

    body {
      background-color: var(--bg-black);
      color: var(--text-white);
      font-family: 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
      min-height: 100vh;
      display: flex;
      flex-direction: column;
      padding: 14px;
      gap: 14px;
    }

    /* HEADER SUPERIOR */
    header {
      display: grid;
      grid-template-columns: 290px 1fr 290px;
      align-items: center;
      background: linear-gradient(180deg, #11160c 0%, #080a06 100%);
      border: 1px solid var(--border-gold);
      border-radius: 12px;
      padding: 12px 20px;
      gap: 16px;
    }

    .brand {
      display: flex;
      align-items: center;
      gap: 12px;
    }

    .brand img, .brand .logo-fallback {
      width: 58px;
      height: 58px;
      object-fit: contain;
      border-radius: 50%;
      background: #fff;
      padding: 2px;
      border: 2px solid var(--metallic-yellow);
      flex-shrink: 0;
    }

    .brand-title {
      color: var(--metallic-yellow);
      font-weight: 800;
      font-size: 1.08rem;
      line-height: 1.25;
    }

    .header-center {
      text-align: center;
      color: var(--metallic-yellow);
      font-weight: 800;
      font-size: 1.15rem;
      letter-spacing: 0.6px;
      line-height: 1.3;
      text-transform: uppercase;
    }

    .header-right {
      text-align: right;
      font-size: 0.82rem;
      line-height: 1.35;
    }

    .header-right .course {
      color: var(--metallic-yellow);
      font-weight: 700;
    }

    .header-right .authors {
      color: var(--text-muted);
      margin-top: 2px;
    }

    /* CONTENEDOR PRINCIPAL 3 COLUMNAS */
    .main-grid {
      display: grid;
      grid-template-columns: 270px 1fr 270px;
      gap: 14px;
      flex: 1;
      min-height: 0;
    }

    .panel {
      background: var(--panel-dark);
      border: 1px solid var(--border-gold);
      border-radius: 12px;
      padding: 14px;
      display: flex;
      flex-direction: column;
    }

    /* COLUMNA IZQUIERDA */
    .nav-list {
      display: flex;
      flex-direction: column;
      gap: 10px;
    }

    .nav-btn {
      display: flex;
      align-items: center;
      gap: 10px;
      width: 100%;
      padding: 13px 14px;
      border-radius: 8px;
      border: 1px solid rgba(136, 153, 63, 0.4);
      background: var(--palm-dark);
      color: var(--text-white);
      font-size: 0.94rem;
      font-weight: 600;
      cursor: pointer;
      text-align: left;
      transition: all 0.2s ease;
    }

    .nav-btn:hover {
      background: var(--palm-hover);
      border-color: var(--metallic-yellow);
    }

    .nav-btn.active {
      background: linear-gradient(90deg, #354d22 0%, #243616 100%);
      border: 1.5px solid var(--metallic-yellow);
      box-shadow: 0 0 12px rgba(249, 200, 13, 0.18);
    }

    .dataset-box {
      margin-top: auto;
      background: var(--panel-card);
      border: 1px solid rgba(136, 153, 63, 0.45);
      border-radius: 10px;
      padding: 14px;
      display: flex;
      align-items: center;
      gap: 12px;
    }

    .dataset-icon {
      font-size: 1.6rem;
      color: var(--metallic-yellow);
    }

    .dataset-text {
      font-size: 0.88rem;
      font-weight: 600;
      color: var(--text-white);
      line-height: 1.3;
    }

    .footer-card {
      margin-top: 12px;
      background: var(--panel-card);
      border: 1px solid var(--border-gold);
      border-radius: 10px;
      padding: 14px;
    }

    .footer-card h4 {
      font-size: 0.85rem;
      color: var(--text-white);
      line-height: 1.35;
      margin-bottom: 8px;
      text-transform: uppercase;
    }

    .footer-card p {
      font-size: 0.76rem;
      color: var(--text-muted);
      line-height: 1.35;
    }

    /* COLUMNA CENTRAL (CHAT & VISTAS) */
    .center-panel {
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      overflow: hidden;
    }

    .center-header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding-bottom: 10px;
      border-bottom: 1px solid rgba(249, 200, 13, 0.25);
      margin-bottom: 12px;
    }

    .center-header h2 {
      font-size: 1.15rem;
      font-weight: 700;
      color: var(--text-white);
    }

    .status-pill {
      font-size: 0.78rem;
      padding: 4px 10px;
      border-radius: 999px;
      background: rgba(136, 153, 63, 0.22);
      border: 1px solid var(--palm-leaf);
      color: var(--metallic-yellow);
      font-weight: 600;
    }

    .tab-view { display: none; flex: 1; flex-direction: column; min-height: 0; }
    .tab-view.active { display: flex; }

    #chat-box {
      flex: 1;
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      gap: 14px;
      padding-right: 6px;
      max-height: 58vh;
    }

    .msg-user {
      align-self: flex-end;
      background: var(--palm-dark);
      border: 1px solid var(--palm-leaf);
      color: var(--text-white);
      padding: 11px 16px;
      border-radius: 12px 12px 2px 12px;
      max-width: 78%;
      font-size: 0.94rem;
      line-height: 1.45;
    }

    .msg-bot-row {
      display: flex;
      align-items: flex-start;
      gap: 10px;
      max-width: 90%;
    }

    .bot-avatar {
      width: 38px;
      height: 38px;
      border-radius: 50%;
      background: #fff;
      padding: 2px;
      border: 1.5px solid var(--metallic-yellow);
      object-fit: contain;
      flex-shrink: 0;
    }

    .msg-bot {
      background: #141910;
      border: 1px solid var(--metallic-yellow);
      color: var(--text-white);
      padding: 14px 16px;
      border-radius: 4px 14px 14px 14px;
      font-size: 0.93rem;
      line-height: 1.5;
      white-space: pre-wrap;
    }

    .chat-form {
      display: flex;
      gap: 10px;
      margin-top: 14px;
      padding-top: 12px;
      border-top: 1px solid rgba(249, 200, 13, 0.2);
    }

    .chat-form input {
      flex: 1;
      background: #090c07;
      border: 1px solid rgba(136, 153, 63, 0.55);
      border-radius: 8px;
      padding: 12px 14px;
      color: var(--text-white);
      font-size: 0.95rem;
      outline: none;
    }

    .chat-form input:focus {
      border-color: var(--metallic-yellow);
    }

    .btn-send {
      background: var(--metallic-yellow);
      color: #050505;
      border: none;
      border-radius: 8px;
      padding: 0 22px;
      font-weight: 800;
      font-size: 0.95rem;
      cursor: pointer;
      display: flex;
      align-items: center;
      gap: 6px;
      transition: transform 0.15s ease, filter 0.15s ease;
    }

    .btn-send:hover {
      filter: brightness(1.08);
      transform: translateY(-1px);
    }

    /* TABLAS SECUNDARIAS */
    .info-card {
      background: var(--panel-card);
      border: 1px solid rgba(136, 153, 63, 0.45);
      border-radius: 10px;
      padding: 16px;
      margin-bottom: 12px;
      overflow-x: auto;
    }

    .info-card h3 {
      color: var(--metallic-yellow);
      margin-bottom: 10px;
      font-size: 1rem;
    }

    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 0.85rem;
    }

    th, td {
      padding: 8px 10px;
      border-bottom: 1px solid rgba(136, 153, 63, 0.25);
      text-align: left;
    }

    th {
      color: var(--metallic-yellow);
      background: rgba(136, 153, 63, 0.15);
    }

    /* COLUMNA DERECHA: MODELOS PREDICTIVOS */
    .right-title {
      font-size: 0.95rem;
      font-weight: 800;
      letter-spacing: 0.5px;
      color: var(--text-white);
      margin-bottom: 12px;
      text-transform: uppercase;
    }

    .metric-card {
      background: var(--panel-card);
      border: 1px solid var(--border-gold);
      border-radius: 10px;
      padding: 12px;
      margin-bottom: 12px;
      text-align: center;
      display: flex;
      flex-direction: column;
      align-items: center;
    }

    .metric-card h4 {
      font-size: 0.9rem;
      font-weight: 600;
      color: var(--text-white);
      margin-bottom: 10px;
    }

    .donut {
      width: 84px;
      height: 84px;
      border-radius: 50%;
      display: flex;
      align-items: center;
      justify-content: center;
      margin-bottom: 10px;
      position: relative;
    }

    .donut::after {
      content: "";
      width: 58px;
      height: 58px;
      background: var(--panel-card);
      border-radius: 50%;
    }

    .donut-log {
      background: conic-gradient(var(--metallic-yellow) 0% 85%, var(--palm-leaf) 85% 100%);
    }

    .donut-lin {
      background: conic-gradient(var(--metallic-yellow) 0% 97.5%, var(--palm-leaf) 97.5% 100%);
    }

    .metric-value {
      font-size: 0.88rem;
      color: var(--text-white);
      font-weight: 600;
    }

    .rf-box {
      width: 100%;
      text-align: left;
      font-size: 0.83rem;
      line-height: 1.5;
      color: var(--text-muted);
      padding-top: 4px;
    }

    .rf-box strong {
      color: var(--metallic-yellow);
    }

    @media (max-width: 1024px) {
      header, .main-grid { grid-template-columns: 1fr; }
      .header-right { text-align: left; }
    }
  </style>
</head>
<body>

  <!-- ENCABEZADO -->
  <header>
    <div class="brand">
      <img src="/static/logo_esparta.png" alt="Logo Esparta" onerror="this.style.display='none'">
      <div class="brand-title">Academia Militar y<br>Pre Policial Esparta</div>
    </div>
    <div class="header-center">
      MODELOS PREDICTIVOS, AGENTE<br>GENERATIVO Y APLICACIÓN WEB<br>PARA POSTULANTES
    </div>
    <div class="header-right">
      <div class="course">Conceptos básicos de IA en<br>Microsoft Azure</div>
      <div class="authors">Carranza Vargas Sthefanie Arelis<br>&amp; Huapaya Huapaya Arturo Florencio</div>
    </div>
  </header>

  <!-- CUERPO PRINCIPAL DE 3 COLUMNAS -->
  <div class="main-grid">

    <!-- COLUMNA IZQUIERDA -->
    <aside class="panel">
      <div class="nav-list">
        <button class="nav-btn active" onclick="switchTab('chat', this)">🤖 Asistente Esparta (Activo)</button>
        <button class="nav-btn" onclick="switchTab('modelos', this)">📈 Modelos Predictivos</button>
        <button class="nav-btn" onclick="switchTab('datos', this)">📊 Visualización de Datos</button>
        <button class="nav-btn" onclick="switchTab('resumen', this)">📋 Resumen Ejecutivo</button>
      </div>

      <div class="dataset-box">
        <div class="dataset-icon">🗄️</div>
        <div class="dataset-text">Dataset: academia-500-postulantes</div>
      </div>

      <div class="footer-card">
        <h4>MODELOS PREDICTIVOS, AGENTE GENERATIVO Y APLICACIÓN WEB PARA POSTULANTES</h4>
        <p>Carranza Vargas Sthefanie Arelis &amp;<br>Huapaya Huapaya Arturo Florencio</p>
      </div>
    </aside>

    <!-- COLUMNA CENTRAL -->
    <main class="panel center-panel">
      <div class="center-header">
        <h2 id="view-title">Asistente-Academia-Esparta</h2>
        <span class="status-pill">Azure AI Foundry • gpt-4o</span>
      </div>

      <!-- VISTA 1: CHATBOT -->
      <div id="tab-chat" class="tab-view active">
        <div id="chat-box">
          <div class="msg-bot-row">
            <img class="bot-avatar" src="/static/logo_esparta.png" alt="Esparta" onerror="this.style.display='none'">
            <div class="msg-bot">¡Bienvenido, postulante! Soy el Asistente Virtual de la Academia Militar y Pre Policial Esparta.

Puedes consultarme sobre preparación académica, entrenamiento físico, simulacros o escribir tus datos (ejemplo: "evaluar 18 horas, 15 simulacros, 14 fisica") para obtener un diagnóstico predictivo.</div>
          </div>
        </div>

        <form class="chat-form" id="chat-form">
          <input id="user-input" type="text" placeholder="Escribe tu consulta o datos aquí..." autocomplete="off" required>
          <button class="btn-send" type="submit">Enviar ➤</button>
        </form>
      </div>

      <!-- VISTA 2: MODELOS PREDICTIVOS -->
      <div id="tab-modelos" class="tab-view">
        <div class="info-card">
          <h3>Algoritmos de Clasificación (Resultado_Postulacion)</h3>
          <table>
            <thead>
              <tr><th>Modelo</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1-Score</th><th>ROC-AUC</th></tr>
            </thead>
            <tbody>
              <tr><td><strong>Logistic Regression</strong></td><td>0.8500</td><td>0.7429</td><td>0.8125</td><td>0.7761</td><td>0.9283</td></tr>
              <tr><td><strong>Random Forest Classifier</strong></td><td>0.8400</td><td>0.7105</td><td>0.8438</td><td>0.7714</td><td>0.9529</td></tr>
              <tr><td><strong>Gradient Boosting Classifier</strong></td><td>0.8400</td><td>0.7353</td><td>0.7812</td><td>0.7576</td><td>0.9513</td></tr>
            </tbody>
          </table>
        </div>

        <div class="info-card">
          <h3>Algoritmos de Regresión (Puntaje_Final_Simulacro)</h3>
          <table>
            <thead>
              <tr><th>Modelo</th><th>R² (Test)</th><th>MAE (Test)</th><th>RMSE (Test)</th><th>R² (5-Fold CV)</th></tr>
            </thead>
            <tbody>
              <tr><td><strong>Linear Regression</strong></td><td>0.9758</td><td>0.2644</td><td>0.3259</td><td>0.9669</td></tr>
              <tr><td><strong>Ridge Regression</strong></td><td>0.9755</td><td>0.2657</td><td>0.3281</td><td>0.9668</td></tr>
              <tr><td><strong>Gradient Boosting Regressor</strong></td><td>0.9632</td><td>0.3211</td><td>0.4022</td><td>0.9455</td></tr>
              <tr><td><strong>Random Forest Regressor</strong></td><td>0.9554</td><td>0.3393</td><td>0.4426</td><td>0.9366</td></tr>
            </tbody>
          </table>
        </div>
      </div>

      <!-- VISTA 3: VISUALIZACIÓN DE DATOS -->
      <div id="tab-datos" class="tab-view">
        <div class="info-card">
          <h3>Muestra del Recurso: academia-500-postulantes (Versión 1)</h3>
          <p style="font-size:0.85rem; color:var(--text-muted); margin-bottom:10px;">500 registros • 10 columnas sin valores faltantes • Azure Machine Learning</p>
          <table>
            <thead>
              <tr><th>Asistencia %</th><th>Meses</th><th>IMC</th><th>H. Entren.</th><th>H. Estudio</th><th>Simulacros</th><th>Físico</th><th>Final</th><th>Ingreso</th></tr>
            </thead>
            <tbody>
              <tr><td>88.1%</td><td>3</td><td>21.8</td><td>14.4</td><td>17.1</td><td>14.49</td><td>11.14</td><td>12.85</td><td>0</td></tr>
              <tr><td>86.2%</td><td>4</td><td>24.2</td><td>14.0</td><td>20.4</td><td>12.71</td><td>14.28</td><td>13.81</td><td>1</td></tr>
              <tr><td>83.9%</td><td>4</td><td>19.1</td><td>10.0</td><td>12.6</td><td>13.15</td><td>12.54</td><td>13.26</td><td>1</td></tr>
              <tr><td>98.3%</td><td>3</td><td>27.5</td><td>12.4</td><td>22.0</td><td>17.88</td><td>15.44</td><td>17.08</td><td>1</td></tr>
              <tr><td>74.9%</td><td>3</td><td>19.7</td><td>12.2</td><td>11.8</td><td>13.89</td><td>6.50</td><td>10.31</td><td>0</td></tr>
            </tbody>
          </table>
        </div>
      </div>

      <!-- VISTA 4: RESUMEN EJECUTIVO -->
      <div id="tab-resumen" class="tab-view">
        <div class="info-card">
          <h3>Arquitectura de la Solución en Microsoft Azure</h3>
          <p style="font-size:0.9rem; line-height:1.6; color:var(--text-muted);">
            • <strong style="color:var(--metallic-yellow);">Azure Machine Learning:</strong> Entrenamiento supervisado sobre <em>Dataset_Academia_Militar.csv</em> (500 postulantes) con partición estratificada 80/20 y validación cruzada 5-Fold.<br><br>
            • <strong style="color:var(--metallic-yellow);">Clasificación Binaria:</strong> Logistic Regression lidera la exactitud en prueba (<strong>0.8500</strong>), mientras Gradient Boosting alcanza <strong>0.9717</strong> de ROC-AUC en 5-Fold CV.<br><br>
            • <strong style="color:var(--metallic-yellow);">Regresión Continua:</strong> Linear Regression logra <strong>R² = 0.9758</strong> (MAE = 0.2644) para estimar el puntaje final del simulacro.<br><br>
            • <strong style="color:var(--metallic-yellow);">Azure AI Foundry:</strong> Agente conversacional <em>Asistente-Academia-Esparta</em> impulsado por <strong>gpt-4o</strong> integrado mediante Flask.
          </p>
        </div>
      </div>
    </main>

    <!-- COLUMNA DERECHA: MODELOS PREDICTIVOS -->
    <aside class="panel">
      <div class="right-title">MODELOS PREDICTIVOS</div>

      <div class="metric-card">
        <h4>Logistic Regression</h4>
        <div class="donut donut-log"></div>
        <div class="metric-value">Accuracy: 0.8500</div>
      </div>

      <div class="metric-card">
        <h4>Linear Regression</h4>
        <div class="donut donut-lin"></div>
        <div class="metric-value">R²: 0.9758</div>
      </div>

      <div class="metric-card" style="margin-bottom:0;">
        <h4>Random Forest</h4>
        <div class="rf-box">
          <div>• Accuracy: <strong>0.8400</strong></div>
          <div>• ROC-AUC (Test): <strong>0.9529</strong></div>
          <div>• R² Regresión: <strong>0.9554</strong></div>
          <div>• Recall: <strong>0.8438</strong></div>
        </div>
      </div>
    </aside>

  </div>

  <script>
    function switchTab(tabId, btn) {
      document.querySelectorAll('.tab-view').forEach(v => v.classList.remove('active'));
      document.querySelectorAll('.nav-btn').forEach(b => b.classList.remove('active'));
      document.getElementById('tab-' + tabId).classList.add('active');
      btn.classList.add('active');

      const titles = {
        chat: 'Asistente-Academia-Esparta',
        modelos: 'Evaluación de Modelos Predictivos (ML)',
        datos: 'Dataset: academia-500-postulantes',
        resumen: 'Resumen Ejecutivo del Proyecto'
      };
      document.getElementById('view-title').textContent = titles[tabId];
    }

    const form = document.getElementById('chat-form');
    const input = document.getElementById('user-input');
    const chatBox = document.getElementById('chat-box');

    form.addEventListener('submit', async (e) => {
      e.preventDefault();
      const text = input.value.trim();
      if (!text) return;

      chatBox.innerHTML += `<div class="msg-user">${escapeHtml(text)}</div>`;
      input.value = '';
      chatBox.scrollTop = chatBox.scrollHeight;

      const loadingId = 'msg-' + Date.now();
      chatBox.innerHTML += `
        <div class="msg-bot-row" id="${loadingId}">
          <img class="bot-avatar" src="/static/logo_esparta.png" alt="Esparta" onerror="this.style.display='none'">
          <div class="msg-bot">Analizando consulta con Azure AI...</div>
        </div>`;
      chatBox.scrollTop = chatBox.scrollHeight;

      try {
        const res = await fetch('/api/chat', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ message: text })
        });
        const data = await res.json();
        document.getElementById(loadingId).querySelector('.msg-bot').textContent = data.reply;
      } catch (err) {
        document.getElementById(loadingId).querySelector('.msg-bot').textContent = 'Error de red al conectar con el servidor.';
      }
      chatBox.scrollTop = chatBox.scrollHeight;
    });

    function escapeHtml(str) {
      return str.replace(/[&<>"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
    }
  </script>
</body>
</html>
"""

@app.route("/")
def home():
    return render_template_string(HTML_TEMPLATE)

@app.route("/api/chat", methods=["POST"])
def chat():
    msg = (request.json or {}).get("message", "").strip()
    if not msg:
        return jsonify({"reply": "Por favor escribe una consulta."})

    prefijo_ml = evaluar_postulante_ml(msg)

    if not API_KEY:
        return jsonify({"reply": prefijo_ml + "Falta configurar AZURE_API_KEY en las variables de entorno."})

    # Intenta primero el endpoint OpenAI v1 de AI Foundry y luego AzureOpenAI estándar
    errores = []
    try:
        client_v1 = OpenAI(base_url=V1_URL, api_key=API_KEY)
        resp = client_v1.chat.completions.create(
            model=DEPLOYMENT,
            messages=[
                {"role": "system", "content": SYS_PROMPT},
                {"role": "user", "content": msg},
            ],
        )
        return jsonify({"reply": prefijo_ml + (resp.choices[0].message.content or "")})
    except Exception as e1:
        errores.append(str(e1))

    for ver in ["2024-10-21", "2024-06-01"]:
        try:
            client_az = AzureOpenAI(azure_endpoint=ROOT_EP, api_key=API_KEY, api_version=ver)
            resp = client_az.chat.completions.create(
                model=DEPLOYMENT,
                messages=[
                    {"role": "system", "content": SYS_PROMPT},
                    {"role": "user", "content": msg},
                ],
            )
            return jsonify({"reply": prefijo_ml + (resp.choices[0].message.content or "")})
        except Exception as e2:
            errores.append(str(e2))

    return jsonify({"reply": f"{prefijo_ml}Error ({DEPLOYMENT} @ {V1_URL}): {errores[0]}"})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=True)
