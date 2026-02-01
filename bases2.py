import streamlit as st
import pandas as pd

#Afficher une photo
st.image('1298882.jpg', caption='Streamlit Logo', width=680)

#Afficher une vidéo
st.video('11.mp4', format='video/mp4', start_time=0)

#Afficher un audio
st.audio('11.mp3', format='audio/mp3', start_time=0)

#Bouttons de selection
#checkbox

state = st.checkbox('Checkbox', value=True)
if state:
    st.write('You checked the box')
else:
    pass

#Bouton radio
radio_btn = st.radio('Radio btn', ('US', 'UK','CMR'))

#btn click
btn = st.button('Click me')

#Selection
select= st.selectbox('select box', ('Audit', 'BMW', 'Mercedes'))

#Multiselect Box
multi_select = st.multiselect('What is your favorite company?', ('Microsoft' ,'Apple', 'Test3'))