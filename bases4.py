import streamlit as st
import pandas as pd

st.markdown("<h1 style='text-align: center; color: blue;'>User Registration</h1>", unsafe_allow_html=True)

# Input fields for user registration
with st.form('Form 1'):
    col1, col2 = st.columns(2)
    first_name = col1.text_input("First Name")
    last_name = col2.text_input("Last Name")
    st.text_input("Email Address")
    st.text_input("password", type='password')
    st.text_input("Confirm Password", type='password')
    day,month,year = st.columns(3)
    day.text_input("Day")
    month.text_input("Month")
    year.text_input("Year")
    


    st_state = st.form_submit_button("Submit")
    if st_state: 
        if first_name == "" and last_name=="":
            st.warning('Please fill above fields')
        else:
            st.success('Submitted Successfujlly')
            st.balloons()

    #SideBar
    p= st.sidebar.radio('Select a style of graph',
        options=('line', 'bar', 'pie'))