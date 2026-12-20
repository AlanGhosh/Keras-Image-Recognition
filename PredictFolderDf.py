from pathlib import Path
import cv2
import keras
import numpy as np
import pandas as pd

model_name = "CropModel.keras"
folder_path = Path("Other Testing")

#--------------------------------------------------------------
class_names = {
    0: "Cherry",
    1: "Coffee-plant",
    2: "Cucumber",
    3: "Fox_nut(Makhana)",
    4: "Lemon",
    5: "Olive-tree",
    6: "Pearl_millet(bajra)",
    7: "Tobacco-plant",
    8: "almond",
    9: "banana",
    10: "cardanom",
    11: "chilli",
    12: "clove",
    13: "coconut",
    14: "cotton",
    15: "gram",
    16: "jowar",
    17: "jute",
    18: "maize",
    19: "mustard-oil",
    20: "papaya",
    21: "pineapple",
    22: "rice",
    23: "soyabean",
    24: "sugarcane",
    25: "sunflower",
    26: "tea",
    27: "tomato",
    28: "wigna-radiati(Mung)",
    29: "wheat",
}
model = keras.models.load_model("CropModel.keras")

def predict_img_array(image_path: Path, model) -> np.ndarray:
    test_img = cv2.imread(str(image_path))
    if test_img is None:
        raise ValueError(f"Could not read image: {image_path}")
    test_img = cv2.cvtColor(test_img, cv2.COLOR_BGR2RGB)
    test_img = cv2.resize(test_img, (224, 224))
    test_img = np.expand_dims(test_img, axis=0)
    return model.predict(test_img, verbose=0)


model = keras.models.load_model(model_name)
columns = ["Picture", "Guess", *class_names.values()]

data = []
for img_path in sorted(folder_path.iterdir()):
    if not img_path.is_file():
        continue
    result = predict_img_array(img_path, model)
    vals = result[0].tolist()
    pred_idx = int(np.argmax(result[0]))
    guess = class_names[pred_idx]
    data.append([img_path.name, guess, *vals])

df = pd.DataFrame(data, columns=columns)


output_path = Path("PredictFolderDD")
df.to_parquet(output_path, index=False)
df.to_csv("crop_predictions.csv", index=False)