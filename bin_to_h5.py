import json
import tensorflow as tf
import tensorflowjs as tfjs
import os

# 1. Load the architecture from the JSON
with open('model.json', 'r') as f:
    model_config = json.load(f)

# 2. Load the model using the tensorflowjs internal loader
# This bypasses the faulty CLI tool
try:
    model = tfjs.converters.load_keras_model('model.json')
    
    # 3. Save as H5
    model.save('keras_model.h5')
    print("\n✅ Success! 'keras_model.h5' has been created.")
    print(f"Model Input Shape: {model.input_shape}")
    
except Exception as e:
    print(f"\n❌ Error: {e}")
    print("\nTry running: pip install tensorflow-decision-forests")
    print("Wait, actually—if it still fails, the JSON might be a 'Graph Model'.")