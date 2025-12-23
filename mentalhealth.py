import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder

# --- 1. KONFIGURASI HALAMAN ---
st.set_page_config(page_title="Screening Kesehatan Mental", page_icon="👋", layout="centered")

# Custom CSS untuk gaya chat
st.markdown("""
    <style>
    .stApp { background-color: #f0f2f6; }
    .chat-bubble { background-color: white; padding: 20px; border-radius: 15px; border-left: 5px solid #4A90E2; box-shadow: 0 2px 5px rgba(0,0,0,0.1); margin-bottom: 20px; }
    .user-greeting { color: #4A90E2; font-weight: bold; font-size: 24px; }
    </style>
    """, unsafe_allow_html=True)

# --- 2. LOAD DATA & TRAIN MODEL (Dibalik Layar) ---
@st.cache_resource
def init_ml():
    df = pd.read_csv('Dataset-Student Mental health.csv')
    df.columns = ['ts', 'gender', 'age', 'course', 'year', 'cgpa', 'marital', 'depression', 'anxiety', 'panic', 'treatment']
    df = df.dropna()
    
    # Standarisasi Tahun (convert ke string dulu)
    df['year'] = df['year'].astype(str).str.strip()
    
    le_dict = {}
    for col in ['gender', 'year', 'cgpa', 'marital']:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        le_dict[col] = le
        
    y = df['depression'].apply(lambda x: 1 if x == 'Yes' else 0)
    X = df[['gender', 'age', 'year', 'cgpa', 'marital']]
    model = LogisticRegression().fit(X, y)
    
    return model, le_dict

model, encoders = init_ml()

# --- 3. LOGIKA INTERAKSI (SESSION STATE) ---
if 'step' not in st.session_state:
    st.session_state.step = 1
    st.session_state.user_data = {}

def next_step():
    st.session_state.step += 1

def reset():
    st.session_state.step = 1
    st.session_state.user_data = {}

# --- 4. TAMPILAN INTERAKTIF ---

st.title("🧠 Sesi Screening Kesehatan Mental")
st.write("---")

# STEP 1: MENYAPA NAMA
if st.session_state.step == 1:
    st.markdown('<div class="chat-bubble">Halo! Saya asisten virtual Anda. Sebelum kita mulai analisisnya, siapa nama Anda?</div>', unsafe_allow_html=True)
    name = st.text_input("Ketik nama Anda di sini:")
    if st.button("Lanjutkan") and name:
        st.session_state.user_data['name'] = name
        next_step()
        st.rerun()

# STEP 2: GENDER
elif st.session_state.step == 2:
    name = st.session_state.user_data['name']
    st.markdown(f'<div class="chat-bubble">Senang bertemu denganmu, <span class="user-greeting">{name}</span>! <br>Pertama, apa jenis kelamin Anda?</div>', unsafe_allow_html=True)
    val = st.radio("Pilih salah satu:", encoders['gender'].classes_)
    if st.button("Simpan & Lanjut"):
        st.session_state.user_data['gender'] = val
        next_step()
        st.rerun()

# STEP 3: USIA
elif st.session_state.step == 3:
    st.markdown('<div class="chat-bubble">Berapa usia Anda saat ini?</div>', unsafe_allow_html=True)
    val = st.number_input("Tulis angka usia:", 15, 50, 20)
    if st.button("Lanjut"):
        st.session_state.user_data['age'] = val
        next_step()
        st.rerun()

# STEP 4: TAHUN STUDI & MARITAL (Status Pernikahan)
elif st.session_state.step == 4:
    st.markdown('<div class="chat-bubble">Bagaimana dengan latar belakang studi dan status pernikahan Anda?</div>', unsafe_allow_html=True)
    year = st.selectbox("Tahun studi saat ini:", encoders['year'].classes_)
    marital = st.radio("Apakah Anda sudah menikah?", encoders['marital'].classes_)
    if st.button("Hampir selesai..."):
        st.session_state.user_data['year'] = year
        st.session_state.user_data['marital'] = marital
        next_step()
        st.rerun()

# STEP 5: CGPA (DATA AKHIR)
elif st.session_state.step == 5:
    st.markdown('<div class="chat-bubble">Terakhir, berapa rentang CGPA (IPK) Anda semester ini?</div>', unsafe_allow_html=True)
    val = st.selectbox("Pilih rentang IPK:", encoders['cgpa'].classes_)
    if st.button("Lihat Hasil Analisis"):
        st.session_state.user_data['cgpa'] = val
        next_step()
        st.rerun()

# STEP 6: HASIL PREDIKSI ML
elif st.session_state.step == 6:
    name = st.session_state.user_data['name']
    st.markdown(f"### Analisis Selesai untuk {name}")
    
    # Menyiapkan data untuk model
    d = st.session_state.user_data
    input_encoded = np.array([[
        encoders['gender'].transform([d['gender']])[0],
        d['age'],
        encoders['year'].transform([d['year']])[0],
        encoders['cgpa'].transform([d['cgpa']])[0],
        encoders['marital'].transform([d['marital']])[0]
    ]])
    
    prob = model.predict_proba(input_encoded)[0][1]
    
    st.write("---")
    if prob > 0.5:
        st.error(f"Halo {name}, berdasarkan analisis Logistic Regression, profil Anda menunjukkan adanya **risiko tinggi** gejala depresi ({prob:.2%}).")
        st.write("Jangan ragu untuk mencari teman bicara atau profesional ya!")
    else:
        st.success(f"Halo {name}, kabar baik! Model menunjukkan profil Anda saat ini berada pada **risiko rendah** ({prob:.2%}).")
        st.write("Tetap semangat menjalani perkuliahan!")

    if st.button("Ulangi Tes"):
        reset()
        st.rerun()