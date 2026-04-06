from tensorflow.keras.models import load_model
from tensorflow.keras.utils import plot_model

# Load the trained model
model = load_model("herbal_model.keras")

# Create vertical architecture diagram
plot_model(
    model,
    to_file="model_architecture_vertical.png",
    show_shapes=True,
    show_layer_names=False,
    expand_nested=False,
    dpi=400,
    rankdir="TB"   # Top to Bottom (vertical)
)

print("Vertical architecture diagram saved as model_architecture_vertical.png")