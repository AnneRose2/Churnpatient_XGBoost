import streamlit as st
import pandas as pd
#Mettre un grand titre
st.title("Hello streamlit app")
#Mettre un sous-titre
st.header("Streamlit app")
st.subheader("Web app development")
#Mettre un texte
st.text("I'm a streamlit developer")

#Caractère spéciaux
st.markdown(" **Hello streamlit** *app*")
st.markdown("---------")
#Raccourci cliquable
st.markdown(" [Streamlit](https://streamlit.io/)")
st.markdown(" [Google](https://www.google.com/)")
#Ecrire une matrice en 2*2 latex
st.latex(r'''\begin{pmatrix} a & b \\ c & d \end{pmatrix}''')
#Afficher un json
json = {"a":"foo", "b":{"c":"bar","d":"baz"}}
st.json(json)
#Afficher un code 
code = """
print("hello world")
def funcy():
    return .;"
"""
st.code(code, language='python')
#Ecrire du texte
st.write("Hello streamlit")
#Afficher les metriques
st.metric(label='Wind Speed', value='120ms', delta='-1.43ms-1')
#Afficher un dataframe
df = pd.DataFrame({
    'Column 1':[1,2,3,4],
    'Column 2':[10,20,30,40]
})
st.table(df)
st.write(df)

