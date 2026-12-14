import cv2
import webbrowser
import time
from deepface import DeepFace
import os
import matplotlib.pyplot as plt

playlists = {
    "happy": "https://open.spotify.com/playlist/37i9dQZF1EIhG07zj9W5SL",
    "sad": "https://open.spotify.com/playlist/189Sow1xr7R94oSKs4kISc",
    "angry": "https://open.spotify.com/playlist/39CyPnN7DhlY6eyaj7mI9P",
    "neutral": "https://open.spotify.com/playlist/37i9dQZF1DWX76Z8XDsZzF",
    "surprise": "https://open.spotify.com/playlist/1bzEiznTmu3KPdEQGIRVQV",
    "fear": "https://open.spotify.com/playlist/37i9dQZF1DWX76Z8XDsZzF",
    "disgust": "https://open.spotify.com/playlist/39CyPnN7DhlY6eyaj7mI9P"
}

quotes = {
    "happy": "Keep smiling, you're doing amazing! 😊",
    "sad": "It's okay to feel sad. Better days are coming! 💙",
    "angry": "Take a deep breath. You got this! 🧘",
    "neutral": "Stay focused, great things are ahead! ⭐",
    "surprise": "Life is full of surprises, enjoy them! 🎉",
    "fear": "Be brave! You are stronger than you think! 💪",
    "disgust": "Shake it off! Focus on good vibes only! ✨"
}

colors = {
    "happy": (0, 255, 255),
    "sad": (255, 100, 0),
    "angry": (0, 0, 255),
    "neutral": (255, 255, 255),
    "surprise": (0, 255, 0),
    "fear": (128, 0, 128),
    "disgust": (0, 128, 128)
}

if not os.path.exists("mood_photos"):
    os.makedirs("mood_photos")

cap = cv2.VideoCapture(0)
last_mood = ""
last_open_time = 0
current_emotion = "Detecting..."
mood_history = []
stable_emotion = "Detecting..."
stable_count = 0

print("Mood Music Player is ON! 🎵")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    try:
        result = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)
        current_emotion = result[0]['dominant_emotion']

        if current_emotion == stable_emotion:
            stable_count += 1
        else:
            stable_count = 0
            stable_emotion = current_emotion

        if stable_count >= 10:
            mood_history.append(current_emotion)

            if current_emotion != last_mood and time.time() - last_open_time > 15:
                if current_emotion in playlists:
                    webbrowser.open(playlists[current_emotion])

                    photo_name = f"mood_photos/{current_emotion}_{int(time.time())}.jpg"
                    cv2.imwrite(photo_name, frame)
                    print(f"📸 Photo saved as {photo_name}")

                    last_mood = current_emotion
                    last_open_time = time.time()

    except:
        current_emotion = "Detecting..."

    overlay = frame.copy()
    if current_emotion in colors:
        color = colors[current_emotion]
        cv2.rectangle(overlay, (0, 0), (frame.shape[1], frame.shape[0]), color, -1)
        frame = cv2.addWeighted(overlay, 0.4, frame, 0.6, 0)

    mood_color = colors.get(current_emotion, (255, 255, 255))
    cv2.putText(frame, f"Mood: {current_emotion.upper()}", (50, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, mood_color, 3)

    quote = quotes.get(current_emotion, "")
    cv2.putText(frame, quote, (20, 140),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    time_left = max(0, 15 - int(time.time() - last_open_time))
    cv2.putText(frame, f"Next change in: {time_left}s", (50, 190),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

    cv2.putText(frame, "Press Q to quit & see mood report!", (50, 240),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)

    cv2.imshow("Mood Music Player", frame)
    cv2.setWindowProperty("Mood Music Player", cv2.WND_PROP_TOPMOST, 1)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

if mood_history:
    mood_counts = {}
    for mood in mood_history:
        mood_counts[mood] = mood_counts.get(mood, 0) + 1

    total = sum(mood_counts.values())
    labels = list(mood_counts.keys())
    percentages = [round((v/total)*100) for v in mood_counts.values()]
    bar_colors = ['#FFD700','#1E90FF','#FF4500','#90EE90','#FF69B4','#9370DB','#20B2AA']

    plt.figure(figsize=(10, 6))
    bars = plt.bar(labels, percentages, color=bar_colors[:len(labels)])
    plt.title("Your Mood Report Today! 😊", fontsize=18)
    plt.xlabel("Mood", fontsize=13)
    plt.ylabel("Percentage %", fontsize=13)
    for bar, pct in zip(bars, percentages):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{pct}%', ha='center', fontsize=12)
    plt.tight_layout()
    plt.savefig("mood_report.png")
    plt.show()
    print("📊 Mood report saved as mood_report.png!")