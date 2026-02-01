import streamlit as st
import pandas as pd

#Upload un fichier
st.title ('Upload file')
#Image
image = st.file_uploader('** Please upload an image**', type=['png', 'jpg'])
if image:
    st.image(image)

#Video
video= st.file_uploader('** Please upload an video**', type=['avi', 'mp4'])
if video:
    st.video(video)

#Input de datas
st.slider('**This is a slider**',min_value=40, max_value=250, value=70)
#input de texte
st.text_input('Entrer a prompt', max_chars= 60)
#input de paragraphe
st.text_area('Course description')
#Data input
st.date_input('Enter a date: ')


