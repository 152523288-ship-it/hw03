import streamlit as st
import numpy as np
from PIL import Image
from src.face_utils import detect, encode, box

st.title("人脸检测系统")
img = st.file_uploader("上传图片", type=["jpg","png"])

if img:
    image = Image.open(img)
    st.image(image, caption="原图")
    arr = np.array(image)
    
    faces = detect(arr)
    if faces:
        res = box(image, faces)
        st.success(f"检测到 {len(faces)} 张人脸")
        st.image(res, caption="结果")
        
        if st.checkbox("查看特征编码"):
            codes = encode(arr)
            st.write("编码前10位：", codes[0][:10])
    else:
        st.warning("未检测到人脸")