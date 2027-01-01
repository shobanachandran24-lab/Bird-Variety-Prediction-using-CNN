# Bird Variety Prediction using CNN

A deep learning web app that identifies 13 bird varieties from a photo. A Convolutional Neural Network (CNN) built with TensorFlow/Keras was trained on a dataset of 2,106 images (80% train, 20% test) and reached about 77% test accuracy.

## Live Demo
[Open the Bird Variety Prediction app](https://bird-variety-prediction-using-cnn-im9srsqbpfpk3gwq776d4z.streamlit.app/)
## Features
- Upload a JPG or PNG bird photo
- See the predicted variety and the model's confidence
- See the top 3 guesses

## Bird varieties
White Crested Hornbill, White Eared Hummingbird, White Necked Raven, White Tailed Tropic, Wild Turkey, Willow Ptarmigan, Wilson's Bird of Paradise, Wood Duck, Wood Thrush, Yellow Bellied Flowerpecker, Yellow Breasted Chat, Yellow Headed Blackbird, Zebra Dove

## Files
- `app.py`: Streamlit app
- `bird_model.keras`: trained model
- `bird_Varities_Model.ipynb`: training notebook
- `requirements.txt`: required libraries

## How to run
```
pip install -r requirements.txt
streamlit run app.py
```
