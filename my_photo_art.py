


import os
import sys
import time
import math
import random

import cv2
import numpy as np
import imageio.v2 as imageio

from PIL import Image, ImageDraw, ImageFont, ImageEnhance


# ============================================================
# SAJINA NUMERICAL PHOTO STUDIO
# ============================================================

# 1. INPUT PHOTO
INPUT_IMAGE = "input.jpg"

# 2. OUTPUT SETTINGS
OUTPUT_WIDTH = 1800
CELL_SIZE = 7

# 3. CHARACTERS
CHAR_SET = "0123456789"

# 4. ANIMATION
ANIM_FRAMES = 32
FPS = 12

# 5. COLOR SETTINGS
# Options: "color", "mono", "matrix"
COLOR_MODE = "color"

# 6. ANIMATION STYLE
# Options: "swirl_converge", "matrix_rain", "scanline"
MORPH_STYLE = "swirl_converge"

# 7. QUALITY
CONTRAST = 2.0
SHARPNESS = 1.5
EDGE_STRENGTH = 0.35

# 8. FILES
OUTPUT_IMAGE = "output_zoom_mosaic.png"
OUTPUT_GIF = "output_reveal.gif"

# Optional MP4 output
CREATE_MP4 = True
OUTPUT_MP4 = "output_reveal.mp4"

RANDOM_SEED = 42


# ============================================================
# FONT
# ============================================================

def get_font(size):

    candidates = [
        "C:/Windows/Fonts/consola.ttf",
        "C:/Windows/Fonts/cour.ttf",
        "C:/Windows/Fonts/arial.ttf"
    ]

    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)

    return ImageFont.load_default()


# ============================================================
# LOAD AND PREPARE PHOTO
# ============================================================

def load_photo(path):

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Photo not found: {path}\n"
            "Place input.jpg in the same folder as this script."
        )

    image = cv2.imread(path)

    if image is None:
        raise ValueError("Cannot read image. Try JPG or PNG.")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    h, w = image.shape[:2]

    new_height = int(h * OUTPUT_WIDTH / w)

    image = cv2.resize(
        image,
        (OUTPUT_WIDTH, new_height),
        interpolation=cv2.INTER_LANCZOS4
    )

    return image


# ============================================================
# IMAGE ENHANCEMENT
# ============================================================

def enhance_photo(image):

    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)

    luminance, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=CONTRAST,
        tileGridSize=(8, 8)
    )

    luminance = clahe.apply(luminance)

    enhanced_lab = cv2.merge((luminance, a, b))

    enhanced = cv2.cvtColor(
        enhanced_lab,
        cv2.COLOR_LAB2RGB
    )

    enhanced = cv2.addWeighted(
        enhanced,
        SHARPNESS,
        cv2.GaussianBlur(enhanced, (0, 0), 2),
        1 - SHARPNESS,
        0
    )

    return enhanced


# ============================================================
# CHARACTER ATLAS
# Each character becomes a small reusable image tile.
# ============================================================

def create_character_atlas():

    font = get_font(CELL_SIZE + 1)

    atlas = []

    for character in CHAR_SET:

        tile = Image.new(
            "L",
            (CELL_SIZE, CELL_SIZE),
            0
        )

        draw = ImageDraw.Draw(tile)

        bbox = draw.textbbox(
            (0, 0),
            character,
            font=font
        )

        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]

        x = (CELL_SIZE - text_width) // 2 - bbox[0]
        y = (CELL_SIZE - text_height) // 2 - bbox[1]

        draw.text(
            (x, y),
            character,
            fill=255,
            font=font
        )

        atlas.append(np.array(tile))

    return np.stack(atlas, axis=0)


# ============================================================
# BUILD DENSE CHARACTER MAP
# ============================================================

def create_character_map(image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2GRAY
    )

    # Edge preservation
    edges = cv2.Canny(gray, 45, 130)

    edges = cv2.GaussianBlur(
        edges,
        (3, 3),
        0
    )

    # Slight edge-aware contrast adjustment
    adjusted = np.clip(
        gray.astype(np.float32)
        + edges.astype(np.float32) * EDGE_STRENGTH,
        0,
        255
    ).astype(np.uint8)

    rows = max(1, image.shape[0] // CELL_SIZE)
    cols = max(1, image.shape[1] // CELL_SIZE)

    # Average luminance per character cell
    small_gray = cv2.resize(
        adjusted,
        (cols, rows),
        interpolation=cv2.INTER_AREA
    )

    # Dark areas get visually denser characters.
    # Bright areas get lighter characters.
    indexes = (
        (255 - small_gray.astype(np.float32))
        * (len(CHAR_SET) - 1) / 255
    ).astype(np.int32)

    indexes = np.clip(
        indexes,
        0,
        len(CHAR_SET) - 1
    )

    # Average original RGB color per cell
    small_color = cv2.resize(
        image,
        (cols, rows),
        interpolation=cv2.INTER_AREA
    )

    return indexes, small_color, rows, cols


# ============================================================
# RENDER ULTRA HIGH RES MOSAIC
# ============================================================

def render_mosaic(
    indexes,
    small_color,
    rows,
    cols,
    atlas
):

    print("Rendering numerical portrait...")

    glyphs = atlas[indexes]

    # Repeat each glyph cell into the final canvas
    mosaic_gray = (
        glyphs.transpose(0, 2, 1, 3)
        .reshape(
            rows * CELL_SIZE,
            cols * CELL_SIZE
        )
    )

    if COLOR_MODE == "mono":

        result = np.stack(
            [mosaic_gray] * 3,
            axis=-1
        )

    else:

        # Expand cell colors to individual character pixels
        colors = np.repeat(
            np.repeat(
                small_color,
                CELL_SIZE,
                axis=0
            ),
            CELL_SIZE,
            axis=1
        )

        if COLOR_MODE == "matrix":
            tint = np.zeros_like(colors)
            tint[:, :, 1] = 255

            colors = tint

        # Combine character brightness with original photo colors
        brightness = mosaic_gray.astype(np.float32) / 255

        result = np.clip(
            colors.astype(np.float32)
            * brightness[:, :, None] * 1.7,
            0,
            255
        ).astype(np.uint8)

    return result


# ============================================================
# CREATE ANIMATION
# ============================================================

def animate_reveal(
    final_image,
    indexes,
    small_color,
    rows,
    cols,
    atlas
):

    print("\nCreating animation...")

    random.seed(RANDOM_SEED)

    frames = []

    height, width = final_image.shape[:2]

    # Use a smaller preview size for faster animation.
    preview_width = min(width, 900)
    preview_height = int(height * preview_width / width)

    final_preview = cv2.resize(
        final_image,
        (preview_width, preview_height),
        interpolation=cv2.INTER_AREA
    )

    rng = np.random.default_rng(RANDOM_SEED)

    # Random reveal order
    order = rng.random((rows, cols))

    for frame_number in range(ANIM_FRAMES):

        start_time = time.time()

        progress = frame_number / max(1, ANIM_FRAMES - 1)

        # Smooth easing
        eased = progress * progress * (3 - 2 * progress)

        reveal = np.zeros(
            (rows, cols),
            dtype=np.float32
        )

        if MORPH_STYLE == "swirl_converge":

            yy, xx = np.indices((rows, cols))

            center_x = cols / 2
            center_y = rows / 2

            distance = np.sqrt(
                (xx - center_x) ** 2
                + (yy - center_y) ** 2
            )

            angle = np.arctan2(
                yy - center_y,
                xx - center_x
            )

            wave = (
                distance / max(rows, cols)
                + angle * 0.035
            )

            reveal = (
                eased * 1.8 - wave
            ) > 0

        elif MORPH_STYLE == "matrix_rain":

            threshold = eased * 1.5

            reveal = (
                order + (np.indices((rows, cols))[0] / rows)
            ) < threshold

        elif MORPH_STYLE == "scanline":

            scan = int(rows * eased)

            yy = np.indices((rows, cols))[0]

            reveal = yy <= scan

        else:

            reveal = order < eased

        reveal = reveal.astype(np.float32)

        # Convert reveal mask to preview resolution
        mask = cv2.resize(
            reveal,
            (preview_width, preview_height),
            interpolation=cv2.INTER_NEAREST
        )

        mask = mask[:, :, None]

        # Scrambled background digits
        noise = rng.integers(
            0,
            256,
            (preview_height, preview_width, 3),
            dtype=np.uint8
        )

        if COLOR_MODE == "matrix":
            noise[:, :, 0] = 0
            noise[:, :, 2] = 0

        elif COLOR_MODE == "mono":
            noise = cv2.cvtColor(
                cv2.cvtColor(noise, cv2.COLOR_RGB2GRAY),
                cv2.COLOR_GRAY2RGB
            )

        # Mix scrambled digits and final portrait
        output = np.where(
            mask > 0.5,
            final_preview,
            noise
        ).astype(np.uint8)

        # A small final fade makes the reveal smoother
        if frame_number == ANIM_FRAMES - 1:
            output = final_preview.copy()

        frames.append(output)

        elapsed = time.time() - start_time

        remaining = (
            ANIM_FRAMES - frame_number - 1
        ) * elapsed

        print(
            f"Frame {frame_number + 1}/{ANIM_FRAMES} "
            f"| Progress: {progress * 100:.1f}% "
            f"| ETA: {remaining:.1f}s"
        )

    print("Saving GIF...")

    imageio.mimsave(
        OUTPUT_GIF,
        frames,
        duration=1 / FPS,
        loop=0
    )

    print("GIF saved:", OUTPUT_GIF)

    if CREATE_MP4:

        print("Saving MP4...")

        try:
            imageio.mimsave(
                OUTPUT_MP4,
                frames,
                fps=FPS,
                codec="libx264",
                quality=8
            )

            print("MP4 saved:", OUTPUT_MP4)

        except Exception as error:

            print("MP4 creation failed:", error)
            print("Your GIF is still available.")

    return frames


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 55)
    print("       SAJINA NUMERICAL PHOTO STUDIO")
    print("=" * 55)

    start = time.time()

    try:

        print("\nLoading original photograph...")

        image = load_photo(INPUT_IMAGE)

        print("Enhancing photograph...")

        enhanced = enhance_photo(image)

        print("Building character map...")

        indexes, small_color, rows, cols = (
            create_character_map(enhanced)
        )

        atlas = create_character_atlas()

        print(
            f"Character grid: {cols} columns x {rows} rows"
        )

        final_image = render_mosaic(
            indexes,
            small_color,
            rows,
            cols,
            atlas
        )

        # Save PNG
        Image.fromarray(final_image).save(
            OUTPUT_IMAGE,
            optimize=True
        )

        print("\nHD mosaic saved:", OUTPUT_IMAGE)

        # Save animated reveal
        animate_reveal(
            final_image,
            indexes,
            small_color,
            rows,
            cols,
            atlas
        )

        print("\n" + "=" * 55)

        print("ALL TASKS COMPLETED!")

        print("PNG:", OUTPUT_IMAGE)
        print("GIF:", OUTPUT_GIF)

        if CREATE_MP4:
            print("MP4:", OUTPUT_MP4)

        print(
            f"Total time: {time.time() - start:.1f} seconds"
        )
        print("\nOpening all generated files...")

        os.startfile(OUTPUT_IMAGE)
        os.startfile(OUTPUT_GIF)

        if CREATE_MP4:
            os.startfile(OUTPUT_MP4)

        print("All files opened successfully!")
        
        
    
    except FileNotFoundError as error:

        print("\nPHOTO ERROR:", error)

    except Exception as error:

        print("\nERROR:", error)

        raise


if __name__ == "__main__":
    main()
