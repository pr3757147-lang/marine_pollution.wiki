Welcome to the marine_pollution wiki!
from flask import Flask, render_template, request, send_from_directory
import joblib
import pandas as pd
from pathlib import Path
from werkzeug.utils import secure_filename
import folium
import torch
import segmentation_models_pytorch as smp
import cv2
import numpy as np



app = Flask(__name__)


# =========================================================
# PROJECT PATHS
# =========================================================

PROJECT_FOLDER = Path(__file__).resolve().parent

UPLOAD_FOLDER = PROJECT_FOLDER / "uploads"

MODEL_PATH = (
    PROJECT_FOLDER
    / "models"
    / "water_quality_model.pkl"
)

OIL_MODEL_PATH = (
    PROJECT_FOLDER
    / "models"
    / "oil_spill_model.pth"
)

OIL_SPILL_FOLDER = (
    PROJECT_FOLDER
    / "data"
    / "oil-spill"
)

MICROPLASTIC_FOLDER = (
    PROJECT_FOLDER
    / "data"
    / "MICROPLASTIC_DATA_BASED_ON_LAT_LONG"
)


UPLOAD_FOLDER.mkdir(exist_ok=True)


# =========================================================
# LOAD WATER QUALITY MODEL
# =========================================================

try:

    model = joblib.load(MODEL_PATH)

    print("Water quality model loaded successfully.")

except Exception as e:

    print("Error loading water quality model:", e)

    model = None


# =========================================================
# LOAD OIL SPILL MODEL
# =========================================================

try:

    oil_model = smp.Unet(
        encoder_name="resnet18",
        encoder_weights=None,
        in_channels=3,
        classes=1
    )

    oil_model.load_state_dict(
        torch.load(
            OIL_MODEL_PATH,
            map_location="cpu"
        )
    )

    oil_model.eval()

    print("Oil spill model loaded successfully.")

except Exception as e:

    print("Error loading oil spill model:", e)

    oil_model = None


# =========================================================
# OIL SPILL PREDICTION FUNCTION
# =========================================================

def predict_oil_spill(image_path):

    if oil_model is None:

        raise Exception(
            "Oil spill model is not loaded."
        )


    # Read image
    original = cv2.imread(
        str(image_path)
    )

    if original is None:

        raise Exception(
            "Unable to read the uploaded image."
        )


    # Convert BGR to RGB
    image = cv2.cvtColor(
        original,
        cv2.COLOR_BGR2RGB
    )


    # Resize image for model prediction
    image = cv2.resize(
        image,
        (128, 128)
    )


    # Normalize
    image = image.astype(
        np.float32
    ) / 255.0


    # HWC -> CHW
    image = np.transpose(
        image,
        (2, 0, 1)
    )


    # Add batch dimension
    image = np.expand_dims(
        image,
        axis=0
    )


    # Convert to PyTorch tensor
    image_tensor = torch.tensor(
        image,
        dtype=torch.float32
    )


    # AI prediction
    with torch.no_grad():

        output = oil_model(
            image_tensor
        )

        probability = torch.sigmoid(
            output
        )

        prediction = (
            probability > 0.5
        ).float()


    # Convert prediction to NumPy mask
    mask = (
        prediction[0, 0]
        .cpu()
        .numpy()
        .astype(np.uint8)
    )


    # =====================================================
    # AFFECTED AREA CALCULATION
    # =====================================================

    predicted_pixels = int(
        mask.sum()
    )

    total_pixels = (
        mask.shape[0]
        * mask.shape[1]
    )

    affected_area = (
        predicted_pixels
        / total_pixels
    ) * 100


    # =====================================================
    # AFFECTED AREA LEVEL
    # =====================================================

    if affected_area < 5:

        affected_level = "Low"

    elif affected_area < 15:

        affected_level = "Medium"

    else:

        affected_level = "High"


    # =====================================================
    # SAVE PREDICTED MASK
    # =====================================================

    mask_image = (
        mask * 255
    ).astype(np.uint8)


    mask_filename = (
        "oil_spill_prediction_mask.png"
    )


    mask_path = (
        UPLOAD_FOLDER
        / mask_filename
    )


    cv2.imwrite(
        str(mask_path),
        mask_image
    )


    # =====================================================
    # TERMINAL OUTPUT
    # =====================================================

    print()
    print("========== OIL SPILL AI ==========")

    print(
        "Predicted oil-spill pixels:",
        predicted_pixels
    )

    print(
        "Total model pixels:",
        total_pixels
    )

    print(
        "Predicted affected area:",
        round(affected_area, 2),
        "%"
    )

    print(
        "Affected area level:",
        affected_level
    )

    print(
        "Predicted mask:",
        mask_filename
    )

    print(
        "=================================="
    )


    # =====================================================
    # RETURN ALL RESULTS
    # =====================================================

    return (
        predicted_pixels,
        total_pixels,
        affected_area,
        affected_level,
        mask_filename
    )


# =========================================================
# HOME / WATER QUALITY
# =========================================================

@app.route(
    "/",
    methods=["GET", "POST"]
)
def home():

    prediction = None

    image_filename = None

    error = None


    if request.method == "POST":

        try:

            ph = request.form.get(
                "ph",
                ""
            ).strip()

            turbidity = request.form.get(
                "turbidity",
                ""
            ).strip()

            temperature = request.form.get(
                "temperature",
                ""
            ).strip()

            do = request.form.get(
                "do",
                ""
            ).strip()

            bod = request.form.get(
                "bod",
                ""
            ).strip()

            lead = request.form.get(
                "lead",
                ""
            ).strip()

            mercury = request.form.get(
                "mercury",
                ""
            ).strip()

            arsenic = request.form.get(
                "arsenic",
                ""
            ).strip()


            values = [
                ph,
                turbidity,
                temperature,
                do,
                bod,
                lead,
                mercury,
                arsenic
            ]


            if any(
                value == ""
                for value in values
            ):

                error = (
                    "Please enter all "
                    "eight water-quality values."
                )


            elif model is None:

                error = (
                    "Water quality model "
                    "could not be loaded."
                )


            else:

                numeric_values = [
                    float(value)
                    for value in values
                ]


                result = model.predict(
                    [numeric_values]
                )[0]


                mapping = {
                    0: "Low",
                    1: "Medium",
                    2: "High"
                }


                try:

                    prediction = mapping.get(
                        int(result),
                        str(result)
                    )

                except Exception:

                    prediction = str(
                        result
                    )


            # Optional uploaded image

            image_file = request.files.get(
                "image_file"
            )


            if (
                image_file
                and image_file.filename
            ):

                filename = secure_filename(
                    image_file.filename
                )


                if filename:

                    image_path = (
                        UPLOAD_FOLDER
                        / filename
                    )

                    image_file.save(
                        image_path
                    )

                    image_filename = filename


        except ValueError:

            error = (
                "Please enter valid numeric "
                "values for all water-quality fields."
            )


        except Exception as e:

            error = (
                f"An error occurred: {e}"
            )


    return render_template(
        "index.html",
        prediction=prediction,
        image_filename=image_filename,
        error=error
    )


# =========================================================
# UPLOADED FILES
# =========================================================

@app.route(
    "/uploads/<filename>"
)
def uploaded_file(filename):

    return send_from_directory(
        UPLOAD_FOLDER,
        filename
    )


# =========================================================
# OIL SPILL AI PREDICTION
# =========================================================

@app.route(
    "/oil-spill-predict",
    methods=["GET", "POST"]
)
def oil_spill_predict():

    result = None

    error = None

    image_filename = None

    mask_filename = None


    if request.method == "POST":

        try:

            image_file = request.files.get(
                "oil_image"
            )


            if (
                not image_file
                or not image_file.filename
            ):

                error = (
                    "Please select an "
                    "oil-spill image."
                )


            else:

                filename = secure_filename(
                    image_file.filename
                )


                if not filename:

                    error = (
                        "Invalid image filename."
                    )


                else:

                    # Save uploaded image
                    image_path = (
                        UPLOAD_FOLDER
                        / filename
                    )


                    image_file.save(
                        image_path
                    )


                    image_filename = filename


                    # Run AI prediction
                    (
                        predicted_pixels,
                        total_pixels,
                        affected_area,
                        affected_level,
                        mask_filename
                    ) = predict_oil_spill(
                        image_path
                    )


                    # Create result dictionary
                    result = {

                        "predicted_pixels":
                            predicted_pixels,

                        "total_pixels":
                            total_pixels,

                        "affected_area":
                            round(
                                affected_area,
                                2
                            ),

                        "affected_level":
                            affected_level

                    }


        except Exception as e:

            error = (
                f"Oil spill prediction error: {e}"
            )


    return render_template(
        "oil_spill_prediction.html",

        result=result,

        image_filename=image_filename,

        mask_filename=mask_filename,

        error=error
    )


# =========================================================
# IMAGE 1002
# =========================================================

@app.route(
    "/image1002"
)
def image1002():

    return send_from_directory(

        OIL_SPILL_FOLDER
        / "train"
        / "labels",

        "1002.png"
    )


@app.route(
    "/show-image1002"
)
def show_image1002():

    return render_template(
        "image1002.html"
    )


# =========================================================
# OIL SPILL DATASET IMAGES
# =========================================================

@app.route(
    "/oil-spill-images"
)
def oil_spill_images():

    image_folder = (
        OIL_SPILL_FOLDER
        / "train"
        / "images"
    )


    image_extensions = {
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp"
    }


    if not image_folder.exists():

        return (
            "Oil spill image folder "
            f"not found: {image_folder}"
        )


    image_files = sorted([

        f.name

        for f in image_folder.iterdir()

        if (
            f.is_file()
            and f.suffix.lower()
            in image_extensions
        )

    ])


    return render_template(

        "oil_spill_images.html",

        image_files=image_files

    )


# =========================================================
# DISPLAY INDIVIDUAL OIL SPILL IMAGE
# =========================================================

@app.route(
    "/oil-spill-image/<path:filename>"
)
def oil_spill_image(filename):

    return send_from_directory(

        OIL_SPILL_FOLDER
        / "train"
        / "images",

        filename
    )


# =========================================================
# MICROPLASTIC DATA
# =========================================================

@app.route(
    "/microplastic"
)
def microplastic():

    csv_path = (
        MICROPLASTIC_FOLDER
        / "SEA_MICRO.csv"
    )


    if not csv_path.exists():

        return (
            "Microplastic CSV not found: "
            f"{csv_path}"
        )


    df = pd.read_csv(
        csv_path
    )


    df.columns = (
        df.columns.str.strip()
    )


    data = df.to_dict(
        orient="records"
    )


    return render_template(

        "microplastic.html",

        data=data

    )


# =========================================================
# MICROPLASTIC MAP
# =========================================================

@app.route(
    "/microplastic-map"
)
def microplastic_map():

    csv_path = (
        MICROPLASTIC_FOLDER
        / "SEA_MICRO.csv"
    )


    if not csv_path.exists():

        return (
            "Microplastic CSV not found: "
            f"{csv_path}"
        )


    df = pd.read_csv(
        csv_path
    )


    df.columns = (
        df.columns.str.strip()
    )


    required_columns = [

        "Latitude",

        "Longitude",

        "Pieces_KM2"

    ]


    for column in required_columns:

        if column not in df.columns:

            return (
                f"Required column "
                f"'{column}' not found in CSV."
            )


    df["Latitude"] = pd.to_numeric(

        df["Latitude"],

        errors="coerce"

    )


    df["Longitude"] = pd.to_numeric(

        df["Longitude"],

        errors="coerce"

    )


    df["Pieces_KM2"] = pd.to_numeric(

        df["Pieces_KM2"],

        errors="coerce"

    )


    df = df.dropna(

        subset=[
            "Latitude",
            "Longitude"
        ]

    )


    if df.empty:

        return (
            "No valid latitude/longitude "
            "data available."
        )


    center_lat = (
        df.iloc[0]["Latitude"]
    )

    center_lon = (
        df.iloc[0]["Longitude"]
    )


    marine_map = folium.Map(

        location=[
            center_lat,
            center_lon
        ],

        zoom_start=4

    )


    for _, row in df.iterrows():

        pieces = row[
            "Pieces_KM2"
        ]


        popup_text = (

            f"Date: "
            f"{row.get('Date', 'N/A')}"
            "<br>"

            f"Latitude: "
            f"{row['Latitude']}"
            "<br>"

            f"Longitude: "
            f"{row['Longitude']}"
            "<br>"

            f"Pieces per KM²: "
            f"{pieces}"

        )


        folium.CircleMarker(

            location=[

                row["Latitude"],

                row["Longitude"]

            ],

            radius=6,

            popup=popup_text,

            color="red",

            fill=True,

            fill_color="red",

            fill_opacity=0.7

        ).add_to(
            marine_map
        )


    map_html = (
        marine_map._repr_html_()
    )


    return render_template(

        "microplastic_map.html",

        map_html=map_html

    )


# =========================================================
# START FLASK APPLICATION
# =========================================================

if __name__ == "__main__":

    app.run(
        debug=True
    )