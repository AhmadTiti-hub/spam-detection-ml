from flask import Flask, request, jsonify
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

app = Flask(__name__)

data = {
    "text": [
        "Win a free iPhone",
        "Claim your prize now",
        "Meeting tomorrow",
        "Send the report",
        "Buy now offer",
        "Project discussion",
        "Win cash now",
        "Review document"
    ],
    "label": ["spam","spam","ham","ham","spam","ham","spam","ham"]
}

df = pd.DataFrame(data)
X = df["text"]
y = df["label"]

vectorizer = TfidfVectorizer()
X_vec = vectorizer.fit_transform(X)

model = LogisticRegression()
model.fit(X_vec, y)

@app.route("/predict", methods=["POST"])
def predict():
    message = request.json["text"]
    vec = vectorizer.transform([message])
    pred = model.predict(vec)
    return jsonify({"prediction": pred[0]})

if __name__ == "__main__":
    app.run(debug=True)
