from model import create_model
from dataset import load_data

print("Loading data...")
x_train,x_test,y_train,y_test = load_data()

print("Creating model...")
model = create_model()

print("Training...")
model.fit(
    x_train,
    y_train,
    epochs=5,
    batch_size=64,
    validation_data=(x_test,y_test)
)

model.save("handwritten_model.h5")

print("Model Saved Successfully!")