from flask import Flask, render_template, request, redirect, session, url_for, flash
import cv2
import numpy as np
import pandas as pd
import spotipy
from spotipy.oauth2 import SpotifyClientCredentials
from tensorflow.keras.models import load_model # type: ignore
from tensorflow.keras.preprocessing.image import img_to_array # type: ignore
import os


USERNAME = "praveen"
PASSWORD = "1234"
SECRET_KEY = "replace_with_a_random_secret_key"

SPOTIFY_CLIENT_ID = "c7f9bf93da704ca682ac32cf9a43bd07"
SPOTIFY_CLIENT_SECRET = "460071d1cd864ed4aff9ddaa93ce7160"

app = Flask(__name__)
app.secret_key = SECRET_KEY


emotion_model = load_model("my_model1.h5")
class_names = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']
print("Model input shape:", emotion_model.input_shape)



sp = spotipy.Spotify(
    auth_manager=SpotifyClientCredentials(
        client_id=SPOTIFY_CLIENT_ID,
        client_secret=SPOTIFY_CLIENT_SECRET
    )
)

emotion_to_keywords = {
    "happy": "happy upbeat",
    "sad": "sad acoustic",
    "angry": "angry rock",
    "fear": "dark ambient",
    "surprise": "exciting edm",
    "disgust": "grunge metal",
    "neutral": "chill instrumental"
}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in {'jpg', 'jpeg', 'png'}

import random

def recommend_songs(emotion, limit=5):
    keyword = emotion_to_keywords.get(emotion.lower(), "pop")
    
    offset = random.randint(0, 50)
    
    results = sp.search(q=keyword, type="track", limit=limit, offset=offset)
    
    songs = [
        {
            "song": item["name"],
            "artist": item["artists"][0]["name"],
            "link": item["external_urls"]["spotify"]
        }
        for item in results["tracks"]["items"]
    ]
    return songs



@app.route("/", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        uname = request.form.get("username")
        pwd = request.form.get("password")
        if uname == USERNAME and pwd == PASSWORD:
            session["user"] = uname
            return redirect(url_for("recommender"))
        flash("Invalid username or password.", "error")
    return render_template("login.html")

@app.route("/recommender", methods=["GET", "POST"])
def recommender():
    if "user" not in session:
        return redirect(url_for("login"))

    detected_emotion = None
    songs = []

    if request.method == "POST":
        file = request.files.get("file")
        if file and allowed_file(file.filename):
            bytes_data = file.read()
            np_img = np.frombuffer(bytes_data, np.uint8)
            img = cv2.imdecode(np_img, cv2.IMREAD_COLOR)

            try:
                resized = cv2.resize(img, (64, 64))  
                rgb_img = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                face_array = img_to_array(rgb_img)
                face_array = face_array.reshape(1, 64, 64, 3) / 255.0


                
                prediction = emotion_model.predict(face_array)
                emotion_index = np.argmax(prediction)
                detected_emotion = class_names[emotion_index]

              
                songs = recommend_songs(detected_emotion)

            except Exception as e:
                flash(f"Error during emotion detection: {str(e)}", "error")
        else:
            flash("Please upload a JPG or PNG image.", "error")

    return render_template(
        "recommender.html",
        user=session["user"],
        detected_emotion=detected_emotion,
        songs=songs
    )

@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect(url_for("login"))


if __name__ == "__main__":
    app.run(debug=True)
