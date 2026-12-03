import streamlit as st
import pandas as pd
st.title("Hello,Streamlit !")
st.write(":streamlit: This is your first streamlit app")
st.text("Lets get started")
#conditional logic with widgets 
name=st.text_input("Enter your name:")
if st.button("Greet"):
    st.success(f"Hello,{name}!")
# File uploading and caching topics 
upload_file = st.file_uploader("Upload a CSV file", type=["csv"])
if upload_file :
    df = pd.read_csv(upload_file)
    st.write("Dataframe:")
    st.dataframe(df)
st.header("This is a header")
st.subheader("This is a subheader")
st.markdown("**Bold**,*Italic*,'Code',[Link](https://streamlit.io)")  
st.code("for i in ranges(5):print(i)", language="python")

st.text_input("Enter your name?")
st.text_area("Write something...")
st.number_input("Pick a number", min_value=0, max_value=100)
st.slider("Choose a range",0,100)
st.selectbox("Select a fruit",["Apple","Banana","Cherry"])
st.multiselect("Choose toppings",["Cheese","Pepperoni","Mushrooms"])
st.radio("Pick one",["Option A","Option B"])
st.checkbox("I agree to the terms")

option = st.radio("Choose view",["Show Chart","Show Table"])
if option =="Show Chart":
    st.write("Chart would appear here")
else:
    st.write("Table would appear here")   
    
with st.form("login_form"):
    username = st.text_input("Username")
    password = st.text_input("Password", type="password")
    submit_button = st.form_submit_button("Login")
    if submit_button:
        st.success(f"Logged in as {username}!")     
       