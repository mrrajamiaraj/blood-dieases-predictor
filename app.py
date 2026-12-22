import streamlit as st

from predictor import FIELDS, load, predict

st.set_page_config(page_title="Blood count classifier", page_icon="🩸")


@st.cache_resource
def load_model():
    return load()


try:
    model, encoder = load_model()
except Exception as exc:
    st.error(f"The model could not be loaded: {exc}. Install the versions in requirements.txt.")
    st.stop()

st.title("Blood count classifier")
st.write("Enter the values from a Complete Blood Count to see how the model classifies them.")
st.warning("Student project, not a medical device. Do not use it to diagnose or treat anyone.")

with st.form("cbc"):
    columns = st.columns(2)
    values = {}
    for position, (name, (label, unit, low, high, start, step)) in enumerate(FIELDS.items()):
        title = f"{label} ({name})" + (f", {unit}" if unit else "")
        values[name] = columns[position % 2].number_input(title, low, high, start, step, key=name)
    submitted = st.form_submit_button("Classify", type="primary")

if submitted:
    shares = predict(model, encoder, values)
    st.subheader(shares.index[0])
    st.write(f"{shares.iloc[0]:.0%} of the model's trees chose this category.")
    st.bar_chart(shares[shares > 0], horizontal=True)
