import streamlit as st
import joblib
import numpy as np

# ----------------------------
# Page Config
# ----------------------------
st.set_page_config(
    page_title="Placement Prediction System",
    page_icon="🎓",
    layout="wide"
)

# ----------------------------
# Load CSS
# ----------------------------
with open("style.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ----------------------------
# Load Model
# ----------------------------
model = joblib.load("logistic_model.pkl")

# ----------------------------
# Header
# ----------------------------

st.markdown(
"""
<div class="header">
    <h1>🎓 Placement Prediction System</h1>
    <p>
        Predict whether a student is likely to get placed based on academic
        performance and skill-related parameters.
    </p>
</div>
""",
unsafe_allow_html=True
)

st.write("")

# ----------------------------
# Layout
# ----------------------------

col1, col2 = st.columns([1,1])

with col1:

    st.markdown("<div class='card'>", unsafe_allow_html=True)

    st.subheader("📝 Student Information")

    cgpa = st.slider(
        "CGPA",
        0.0,
        10.0,
        7.5,
        0.1
    )

    internships = st.number_input(
        "Internships",
        min_value=0,
        max_value=10,
        value=1
    )

    aptitude = st.slider(
        "Aptitude Score",
        0,
        100,
        70
    )

    communication = st.slider(
        "Communication Skills",
        1,
        10,
        5
    )

    projects = st.number_input(
        "Projects",
        min_value=0,
        max_value=15,
        value=2
    )

    st.markdown("</div>", unsafe_allow_html=True)

with col2:

    st.markdown("<div class='card'>", unsafe_allow_html=True)

    st.subheader("📊 Student Summary")

    c1, c2 = st.columns(2)
    c1.metric("CGPA", cgpa)
    c2.metric("Internships", internships)

    c3, c4 = st.columns(2)
    c3.metric("Aptitude", aptitude)
    c4.metric("Communication", communication)

    st.metric("Projects", projects)

    st.markdown("</div>", unsafe_allow_html=True)

st.write("")

# ----------------------------
# Prediction
# ----------------------------

if st.button("🚀 Predict Placement", use_container_width=True):

    sample = np.array([[cgpa,
                        internships,
                        aptitude,
                        communication,
                        projects]])

    prediction = model.predict(sample)

    if prediction[0] == 1:

        st.success("🎉 Congratulations! The student is likely to be PLACED.")

        st.balloons()

    else:

        st.error("❌ The student is likely to NOT be placed.")

st.write("")

st.markdown("---")

st.markdown(
"""
<div class="footer">
Machine Learning Placement Prediction System<br>
Built using <b>Python • Scikit-Learn • Streamlit</b>
</div>
""",
unsafe_allow_html=True
)