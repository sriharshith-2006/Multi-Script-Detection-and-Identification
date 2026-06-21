from pathlib import Path
import shutil

# =====================================================
# Automatically use folders next to this script
# =====================================================

BASE_DIR = Path(__file__).parent

IMAGES_DIR = BASE_DIR / "Images"
ANNOTATIONS_DIR = BASE_DIR / "ANNOTATIONS"
OUTPUT_DIR = BASE_DIR / "clean_dataset"

OUTPUT_IMAGES = OUTPUT_DIR / "Images"
OUTPUT_ANN = OUTPUT_DIR / "ANNOTATIONS"

OUTPUT_IMAGES.mkdir(parents=True, exist_ok=True)
OUTPUT_ANN.mkdir(parents=True, exist_ok=True)

# =====================================================
# Languages in your dataset
# =====================================================

LANGUAGES = {
    "Latin",
    "English",
    "Telugu",
    "Hindi",
    "Tamil",
    "Kannada",
    "Malayalam",
    "Gujarati",
    "Bangla",
    "Punjabi",
    "Urdu",
    "Odia",
    "Marathi",
}

# =====================================================
# Collect all images
# =====================================================

VALID_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
}

image_files = sorted(
    [
        f
        for f in IMAGES_DIR.iterdir()
        if f.is_file() and f.suffix.lower() in VALID_EXTENSIONS
    ]
)

print(f"\nFound {len(image_files)} images.\n")

count = 1
processed = 0
missing_annotations = 0
bad_lines = 0

# =====================================================
# Process every image
# =====================================================

for img in image_files:

    annotation = ANNOTATIONS_DIR / (img.stem + ".txt")

    if not annotation.exists():
        print(f" Missing annotation : {img.name}")
        missing_annotations += 1
        continue

    # -------------------------------------
    # Copy image with new numbering
    # -------------------------------------

    new_image = OUTPUT_IMAGES / f"{count}{img.suffix.lower()}"
    shutil.copy2(img, new_image)

    # -------------------------------------
    # Create new annotation
    # -------------------------------------

    new_annotation = OUTPUT_ANN / f"{count}.txt"

    with open(annotation, "r", encoding="utf-8") as f:
        lines = f.readlines()

    with open(new_annotation, "w", encoding="utf-8") as out:

        for line in lines:

            line = line.strip()

            if not line:
                continue

            parts = [x.strip() for x in line.split(",")]

            # ---------------------------------------------------
            # FORMAT 1
            # image_id,x1,y1,x2,y2,x3,y3,x4,y4,language
            # ---------------------------------------------------

            if len(parts) == 10 and parts[-1] in LANGUAGES:

                coords = parts[1:9]
                language = parts[9]

            # ---------------------------------------------------
            # FORMAT 2
            # x1,y1,x2,y2,x3,y3,x4,y4,language,transcription
            # ---------------------------------------------------

            elif len(parts) >= 10 and parts[8] in LANGUAGES:

                coords = parts[:8]
                language = parts[8]

            else:
                print(f" Bad line in {annotation.name}")
                print(line)
                bad_lines += 1
                continue

            newline = ",".join([str(count)] + coords + [language])

            out.write(newline + "\n")

    print(f"{img.name}  --->  {count}{img.suffix.lower()}")

    processed += 1
    count += 1

# =====================================================
# Summary
# =====================================================

print("\n======================================")
print("Dataset conversion completed!")
print("======================================")
print(f"Images processed      : {processed}")
print(f"Missing annotations   : {missing_annotations}")
print(f"Bad annotation lines  : {bad_lines}")
print(f"Output folder         : {OUTPUT_DIR.resolve()}")
print("======================================")