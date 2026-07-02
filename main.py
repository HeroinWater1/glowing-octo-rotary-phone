from contextlib import nullcontext

import numpy as np
import cv2
import os

file_names = os.listdir(r"C:\Users\akzho\PycharmProjects\glowing-octo-rotary-phone\dataset")

# cap = cv2.VideoCapture(0)

###
path = r"C:\Users\akzho\PycharmProjects\glowing-octo-rotary-phone\dataset"
file_names = os.listdir(path)

result = []
orb = cv2.ORB_create()

for index, file_name in enumerate(file_names):
    image = cv2.imread(path + "\\"+file_name)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


    kp, desc = orb.detectAndCompute(gray, None)
    print(desc.dtype)

    result.append({
        "desc" : desc,
        "kp" : kp,
        "location" : path + "\\"+file_name
    })
###


