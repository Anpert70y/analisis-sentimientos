import re
import joblib
import streamlit as st

st.set_page_config(page_title="Analizador de Sentimientos", page_icon="💬")

@st.cache_resource
def load_model():
    return joblib.load("modelo_sentimientos.joblib")

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'<.*?>', ' ', text)
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

model = load_model()

st.title("💬 Analizador de Sentimientos (NLP)")
st.write("Escribe o pega una reseña en inglés para clasificar su sentimiento.")

user_input = st.text_area("Reseña del cliente:", height=150, placeholder="Ej: The product quality exceeded my expectations!")

if st.button("Analizar Sentimiento"):
    if not user_input.strip():
        st.warning("Por favor, ingresa un texto antes de analizar.")
    else:
        cleaned = clean_text(user_input)
        prediction = model.predict([cleaned])[0]
        probabilities = model.predict_proba([cleaned])[0]
        confidence = probabilities.max() * 100

        st.subheader("Resultado:")
        if prediction == "Positivo":
            st.success(f"**Sentimiento:** {prediction} 😊")
        elif prediction == "Negativo":
            st.error(f"**Sentimiento:** {prediction} 😞")
        else:
            st.info(f"**Sentimiento:** {prediction} 😐")

        st.metric(label="Confianza del modelo", value=f"{confidence:.2f}%")