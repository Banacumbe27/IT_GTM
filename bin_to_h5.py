import json
import tensorflow as tf
import tensorflowjs as tfjs
import os


with open('model.json', 'r') as f:
    model_config = json.load(f)



model = tfjs.converters.load_keras_model('model.json')


model.save('keras_model.h5')

    
