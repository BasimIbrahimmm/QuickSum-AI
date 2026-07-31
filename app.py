from flask import Flask, request, jsonify, render_template
from transformers import pipeline
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

print("Starting app...")

summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

print("Model loaded successfully")

# Landing Page
@app.route("/")
def home():
    return render_template("index.html")

# Summarizer Page
@app.route("/summarizer")
def summarizer_page():
    return render_template("summarizer.html")

# Summarization API
@app.route("/summarize", methods=["POST"])
def summarize():
    data = request.get_json()
    text = data.get("text", "")

    # Count the input words
    input_words = len(text.split())

    # CRUCIAL: Force the target length to be exactly 45% to 55% of the input
    target_max_words = int(input_words * 0.55)
    target_min_words = int(input_words * 0.45)

    # Prevent errors for very short texts
    if target_min_words < 10:
        target_min_words = 10
    if target_max_words <= target_min_words:
        target_max_words = target_min_words + 20

    # Generate the summary with strict length bounds
    result = summarizer(
        text,
        max_length=target_max_words,
        min_length=target_min_words,
        do_sample=False
    )

    return jsonify({
        "summary": result[0]["summary_text"]
    })

if __name__ == "__main__":
    app.run(debug=True, port=5001)