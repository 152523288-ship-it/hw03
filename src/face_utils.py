import face_recognition
from PIL import Image, ImageDraw
import numpy as np

def detect(img):
    return face_recognition.face_locations(img)

def encode(img):
    return face_recognition.face_encodings(img)

def box(img, locations):
    draw = ImageDraw.Draw(img)
    for (t,r,b,l) in locations:
        draw.rectangle([l,t,r,b], outline="red", width=3)
    return img