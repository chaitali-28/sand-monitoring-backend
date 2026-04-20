from flask import Flask, Response, jsonify
import cv2
from ultralytics import YOLO
import datetime

app = Flask(__name__)

# Load YOLO model
model = YOLO("yolov8n.pt")

# Camera start
cap = cv2.VideoCapture(0)

alerts = []

def generate_frames():
    global alerts, cap

    while True:
        success, frame = cap.read()

        # If camera stops, restart it
        if not success:
            cap.release()
            cap = cv2.VideoCapture(0)
            continue

        # Run detection
        results = model(frame)

        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                label = model.names[cls]

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                # Draw box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                # Label text
                cv2.putText(frame, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                # ALWAYS create alert (fixes your issue)
                alert = {
                    "object": label,
                    "time": str(datetime.datetime.now()),
                    "risk": "HIGH" if label in ["truck", "car"] else "MEDIUM",
                    "status": "active"
                }

                alerts.append(alert)

        # Limit alerts size (avoid crash after long time)
        if len(alerts) > 50:
            alerts = alerts[-50:]

        _, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


@app.route('/video')
def video():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/alerts')
def get_alerts():
    return jsonify(alerts)


if __name__ == '__main__':
    app.run(debug=True)