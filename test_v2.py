
import tensorflow as tf

model = tf.keras.models.load_model(
    "models/heart_sound_cnn_v2.keras"
)

threshold = float(
    open("models/threshold_v2.txt").read().strip()
)

print("V2 model loaded successfully!")
print("Input shape:", model.input_shape)
print("Threshold:", threshold)
