from flask import Flask, render_template, request
from test import predict_sentiment 

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        review = request.form['review']
        prediction = predict_sentiment(review)
        return render_template('index.html', prediction_text=f"Predicted Sentiment: {prediction}")

if __name__ == '__main__':
    app.run(debug=True)
