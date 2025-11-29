# app.py
# @Abhishek pp
# github-abiek12

from flask import Flask, render_template, request, url_for
import re
import nltk
import pickle
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords

# Ensure NLTK data is available; these calls are safe to run repeatedly.
nltk.download('punkt', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('stopwords', quiet=True)

app = Flask(__name__, template_folder='templates', static_folder='static')

# Load your trained model & tfidf vectorizer (should already be in project root)
loaded_model = pickle.load(open("model.pkl", "rb"))
vector = pickle.load(open("vector.pkl", "rb"))

lemmatizer = WordNetLemmatizer()
stpwrds = set(stopwords.words('english'))

def fake_news_det(news_text: str):
    """
    Preprocess and predict. Returns the numeric prediction (e.g., 0 or 1).
    """
    review = re.sub(r'[^a-zA-Z\s]', '', str(news_text))
    review = review.lower()
    tokens = nltk.word_tokenize(review)
    filtered = [lemmatizer.lemmatize(t) for t in tokens if t not in stpwrds]
    input_data = [' '.join(filtered)]
    vectorized = vector.transform(input_data)
    prediction = loaded_model.predict(vectorized)
    return prediction  # numpy array-like, prediction[0] is label

# Routes
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    prediction_text = None
    raw_input = None
    if request.method == 'POST':
        raw_input = request.form.get('news') or request.form.get('news_text') or ''
        pred = fake_news_det(raw_input)
        if hasattr(pred, '__len__'):
            val = int(pred[0])
        else:
            val = int(pred)
        if val == 1:
            prediction_text = "⚠️ Prediction: Looking Fake News"
        else:
            prediction_text = "✅ Prediction: Looking Real News"
    return render_template('prediction.html', prediction_text=prediction_text, raw_input=raw_input)

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/contact')
def contact():
    return render_template('contact.html')

if __name__ == '__main__':
    app.run(debug=True)



# from flask import Flask, render_template, request
# import pandas as pd
# import sklearn
# import itertools
# import numpy as np
# import seaborn as sb
# import re
# import nltk
# import pickle
# from sklearn.feature_extraction.text import TfidfVectorizer
# from matplotlib import pyplot as plt
# from sklearn.linear_model import PassiveAggressiveClassifier
# from nltk.stem import WordNetLemmatizer
# from nltk.corpus import stopwords

# app = Flask(__name__,template_folder='./templates',static_folder='./static')

# loaded_model = pickle.load(open("model.pkl", 'rb'))
# vector = pickle.load(open("vector.pkl", 'rb'))
# lemmatizer = WordNetLemmatizer()
# stpwrds = set(stopwords.words('english'))
# corpus = []

# def fake_news_det(news):
#     review = news
#     review = re.sub(r'[^a-zA-Z\s]', '', review)
#     review = review.lower()
#     review = nltk.word_tokenize(review)
#     corpus = []
#     for y in review :
#         if y not in stpwrds :
#             corpus.append(lemmatizer.lemmatize(y))
#     input_data = [' '.join(corpus)]
#     vectorized_input_data = vector.transform(input_data)
#     prediction = loaded_model.predict(vectorized_input_data)
     
#     return prediction

        

# @app.route('/')
# def home():
#     return render_template('index.html')


# @app.route('/predict', methods=['GET','POST'])
# def predict():
#     if request.method == 'POST':
#         message = request.form['news']
#         pred = fake_news_det(message)
#         print(pred)
#         def predi(pred):
#             if pred[0] == 1:
#               res="Prediction of the News :  Looking Fake News📰"
#             else:
#               res="Prediction of the News : Looking Real News📰 "
#             return res
#         result=predi(pred)
#         return render_template("prediction.html",  prediction_text="{}".format(result))
#     else:
#         return render_template('prediction.html', prediction="Something went wrong")



# if __name__ == '__main__':
#     app.run(debug=True)