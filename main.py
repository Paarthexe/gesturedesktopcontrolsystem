import os
import json
import cv2
import time
import base64
import subprocess
import numpy as np
from flask import Flask, request, jsonify, render_template
import mediapipe as mp
from keras import layers, models
from keras.models import load_model
import pyautogui
import groq

GROQ_API_KEY = os.environ.get("GROQ")

groq_client = groq.Groq(api_key=GROQ_API_KEY)

def groq_generate_python(description):
    system_prompt = """
You are on macOS Tahoe.
You are an AI that outputs ONLY runnable Python code.
No explanations. No commentary.
Allowed imports: subprocess, pyautogui, time, os.
For macOS apps, use:
subprocess.Popen(["open", "/System/Applications/<App>.app"])
"""

    prompt = f"{system_prompt}\nUser command: {description}"

    response = groq_client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": description}
        ],
        temperature=0.2
    )

    code = response.choices[0].message.content.strip()

    if code.startswith("```"):
        code = code.split("```")[1].replace("python", "").strip()

    return "import subprocess\nimport os\nimport pyautogui\n" + code

def run_llm_script(code):
    with open("groq_task.py", "w") as f:
        f.write(code)
    subprocess.Popen(["python3", "groq_task.py"])


app = Flask(__name__)

DATA_DIR = "data"
DATASET_DIR = os.path.join(DATA_DIR, "dataset")
LABEL_FILE = os.path.join(DATA_DIR, "labels.json")
CONTROL_FILE = os.path.join(DATA_DIR, "controls.json")
MODEL_FILE = os.path.join(DATA_DIR, "model.h5")

os.makedirs(DATASET_DIR, exist_ok=True)

MODEL = None
LIVE_MODE = False
last_gesture = None
last_time = 0

mp_hands = mp.solutions.hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)


def load_json(path, default):
    if not os.path.exists(path):
        with open(path, "w") as f: json.dump(default, f)
        return default
    try:
        with open(path) as f: return json.load(f)
    except:
        with open(path, "w") as f: json.dump(default, f)
        return default

def save_json(path, data):
    with open(path, "w") as f:
        json.dump(data, f, indent=4)

def extract_landmarks_safe(hand):
    if len(hand.landmark) != 21:
        return None
    wrist = hand.landmark[0]
    bx, by, bz = wrist.x, wrist.y, wrist.z
    pts = []
    for lm in hand.landmark:
        pts.extend([lm.x - bx, lm.y - by, lm.z - bz])
    return np.array(pts) if len(pts) == 63 else None



@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/labels")
def api_labels():
    return jsonify(load_json(LABEL_FILE, {}))

@app.route("/api/add_label", methods=["POST"])
def api_add_label():
    name = request.json["name"]
    labels = load_json(LABEL_FILE, {})
    if name in labels:
        return jsonify({"error": "exists"}), 400
    labels[name] = len(labels)
    save_json(LABEL_FILE, labels)
    return jsonify({"success": True})

@app.route("/api/delete_label", methods=["POST"])
def api_delete_label():
    name = request.json["name"]
    labels = load_json(LABEL_FILE, {})
    if name not in labels:
        return jsonify({"error": "not found"}), 400
    fp = os.path.join(DATASET_DIR, f"{name}.npy")
    if os.path.exists(fp):
        os.remove(fp)
    del labels[name]
    labels = {g: i for i, g in enumerate(labels.keys())}
    save_json(LABEL_FILE, labels)
    return jsonify({"success": True})


@app.route("/api/controls")
def api_controls():
    return jsonify(load_json(CONTROL_FILE, {}))

@app.route("/api/set_control", methods=["POST"])
def api_set_control():
    d = request.json
    controls = load_json(CONTROL_FILE, {})
    controls[d["gesture"]] = {"type": d["type"], "value": d["value"]}
    save_json(CONTROL_FILE, controls)
    return jsonify({"success": True})

record_target = None
record_buffer = []

@app.route("/api/start_record", methods=["POST"])
def start_record():
    global record_target, record_buffer
    record_target = request.json["gesture"]
    record_buffer = []
    return jsonify({"success": True})

@app.route("/api/stop_record", methods=["POST"])
def stop_record():
    global record_target, record_buffer
    g = record_target
    record_target = None
    arr = np.array(record_buffer)
    fp = os.path.join(DATASET_DIR, f"{g}.npy")
    if os.path.exists(fp):
        old = np.load(fp)
        arr = np.vstack([old, arr])
    np.save(fp, arr)
    return jsonify({"saved": len(arr)})

@app.route("/api/frame_record", methods=["POST"])
def api_frame_record():
    global record_target, record_buffer
    if not record_target:
        return jsonify({"success": True})

    raw = request.json["frame"].split(",")[1]
    img = cv2.imdecode(np.frombuffer(base64.b64decode(raw), np.uint8), cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    res = mp_hands.process(rgb)

    if res.multi_hand_landmarks:
        lm = extract_landmarks_safe(res.multi_hand_landmarks[0])
        if lm is not None:
            record_buffer.append(lm.tolist())

    return jsonify({"success": True})

def build_model(n):
    m = models.Sequential([
        layers.Dense(128, activation="relu", input_shape=(63,)),
        layers.Dropout(0.2),
        layers.Dense(64, activation="relu"),
        layers.Dense(n, activation="softmax")
    ])
    m.compile(optimizer="adam",
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])
    return m

@app.route("/api/train", methods=["POST"])
def api_train():
    global MODEL
    labels = load_json(LABEL_FILE, {})
    X, y = [], []
    for g, i in labels.items():
        fp = os.path.join(DATASET_DIR, f"{g}.npy")
        if os.path.exists(fp):
            arr = np.load(fp)
            X.extend(arr)
            y.extend([i] * len(arr))
    if not X:
        return jsonify({"error": "no data"}), 400
    X = np.array(X)
    y = np.array(y)
    MODEL = build_model(len(labels))
    MODEL.fit(X, y, epochs=20, batch_size=32)
    MODEL.save(MODEL_FILE)
    return jsonify({"success": True})



@app.route("/api/live_toggle", methods=["POST"])
def api_live_toggle():
    global LIVE_MODE
    LIVE_MODE = request.json["mode"]
    return jsonify({"success": True, "live": LIVE_MODE})

@app.route("/api/live", methods=["POST"])
def api_live():
    global MODEL, LIVE_MODE, last_gesture, last_time

    if not LIVE_MODE:
        return jsonify({"gesture": None})

    if MODEL is None:
        if os.path.exists(MODEL_FILE):
            MODEL = load_model(MODEL_FILE)
        else:
            return jsonify({"gesture": None})

    raw = request.json["frame"].split(",")[1]
    img = cv2.imdecode(
        np.frombuffer(base64.b64decode(raw), np.uint8),
        cv2.IMREAD_COLOR
    )

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    res = mp_hands.process(rgb)

    labels = load_json(LABEL_FILE, {})
    inv = {v: k for k, v in labels.items()}

    if not res.multi_hand_landmarks:
        return jsonify({"gesture": None})

    lm = extract_landmarks_safe(res.multi_hand_landmarks[0])
    if lm is None:
        return jsonify({"gesture": None})

    p = MODEL.predict(np.expand_dims(lm, 0), verbose=0)
    gid = int(np.argmax(p))
    conf = float(np.max(p))
    g = inv[gid]

    CONF_THRESH = 0.50
    COOLDOWN = 1.5
    now = time.time()

    if conf < CONF_THRESH:
        return jsonify({"gesture": None})

    if g == last_gesture and (now - last_time) < COOLDOWN:
        return jsonify({"gesture": g, "confidence": conf})

    last_gesture = g
    last_time = now

    controls = load_json(CONTROL_FILE, {})

    if g in controls:
        cfg = controls[g]
        print("CONTROL:", cfg)

        if cfg["type"] == "key":
            pyautogui.press(cfg["value"])

        elif cfg["type"] == "shortcut":
            pyautogui.hotkey(*cfg["value"].split(","))

        elif cfg["type"] == "llm_task":
            code = groq_generate_python(cfg["value"])

            print(code)

            run_llm_script(code)

    return jsonify({"gesture": g, "confidence": conf})


if __name__ == "__main__":
    if os.path.exists(MODEL_FILE):
        MODEL = load_model(MODEL_FILE)
    app.run(debug=False, port=5000)