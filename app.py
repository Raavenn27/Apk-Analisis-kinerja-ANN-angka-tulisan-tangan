import os
import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

NAVY, CORAL, MINT, BG = "#292835", "#F9866F", "#9BE297", "#EAF6F6"
st.set_page_config(page_title="Analisis ANN MNIST", page_icon="🔢", layout="wide")
st.markdown(f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Barlow:wght@400;600&display=swap');
.stApp {{background:{BG}; color:{NAVY}; font-family:'Barlow',sans-serif}}
.stApp h1,.stApp h2,.stApp h3,.stApp p,.stApp label {{color:{NAVY}}}
h1,h2,h3 {{font-family:'Bebas Neue',sans-serif!important; letter-spacing:.5px}}
[data-testid="stSidebar"] {{background:{NAVY}}}
[data-testid="stSidebar"] p,[data-testid="stSidebar"] h2 {{color:{CORAL}}}
.kartu {{background:#fff; border-radius:8px; overflow:hidden; margin-bottom:12px}}
.kepala {{background:{NAVY}; color:#fff; padding:8px 14px; border-radius:8px 8px 0 0;
 font:1.2rem 'Bebas Neue',sans-serif}}
.isi {{padding:12px 14px}}
.angka {{font:2.3rem 'Bebas Neue',sans-serif}}
.ket {{font-size:.85rem; color:#5d5c6b}}
</style>""", unsafe_allow_html=True)


def kartu(judul, angka, ket):
    st.markdown(f'<div class="kartu"><div class="kepala">{judul}</div><div class="isi">'
                f'<div class="angka">{angka}</div><div class="ket">{ket}</div></div></div>',
                unsafe_allow_html=True)


def kepala(judul):
    st.markdown(f'<div class="kepala">{judul}</div>', unsafe_allow_html=True)


def grafik(chart, latar="#fff", tinggi=260):
    st.altair_chart(chart.properties(height=tinggi, background=latar, padding={"left": 12, "right": 12, "top": 12, "bottom": 12}),
                    use_container_width=True, theme=None)


@st.cache_resource
def muat():
    return joblib.load("model.joblib")


def siapkan(img):
    """Samakan gambar unggahan dengan format MNIST: angka putih, latar hitam, 28x28."""
    rgba = img.convert("RGBA")
    latar = Image.new("RGBA", rgba.size, "white")
    abu = np.array(Image.alpha_composite(latar, rgba).convert("L"))
    if np.median(abu) > 127:
        abu = 255 - abu
    abu = np.where(abu > 60, abu, 0).astype(np.uint8)
    kotak = Image.fromarray(abu).getbbox()
    if kotak is None:
        return None
    angka = ImageOps.contain(Image.fromarray(abu).crop(kotak), (20, 20))
    kanvas = Image.new("L", (28, 28), 0)
    kanvas.paste(angka, ((28 - angka.width) // 2, (28 - angka.height) // 2))
    return np.array(kanvas)


if not os.path.exists("model.joblib"):
    st.error("File model.joblib belum ada. Jalankan `python train.py` terlebih dahulu.")
    st.stop()
d = muat()
tabel = pd.DataFrame(d["hasil"])
ann = tabel.set_index("Model").loc["ANN"]
terbaik = tabel.loc[tabel["Akurasi CV"].idxmax(), "Model"]

with st.sidebar:
    st.header("MNIST Lab")
    menu = st.radio("Menu", ["Dashboard", "Data", "Evaluasi", "Prediksi"])

st.title("Analisis kinerja ANN pada angka tulisan tangan")

if menu == "Dashboard":
    k = st.columns(4)
    with k[0]: kartu("Total data", f"{d['n_latih'] + d['n_uji']:,}", f"{d['n_latih']:,} latih, {d['n_uji']:,} uji")
    with k[1]: kartu("Akurasi ANN", f"{ann['Akurasi Uji']:.2%}", "Pada data uji")
    with k[2]: kartu("F1-score ANN", f"{ann['F1']:.2%}", "Rata-rata makro")
    with k[3]: kartu("Model terbaik", terbaik, "Berdasarkan akurasi CV")
    kiri, kanan = st.columns([1, 3])
    with kiri:
        kartu("Arsitektur ANN", " - ".join(map(str, d["arsitektur"])), "Input, hidden layer, output")
        kartu("Epoch ANN", len(d["loss"]), "Dengan early stopping")
    with kanan:
        kepala("Kurva loss pelatihan ANN")
        df = pd.DataFrame({"Epoch": range(1, len(d["loss"]) + 1), "Loss": d["loss"]})
        grafik(alt.Chart(df).mark_line(color=NAVY, point=alt.OverlayMarkDef(color=CORAL, size=60))
               .encode(x="Epoch:Q", y="Loss:Q", tooltip=["Epoch", "Loss"]))
    kepala("Perbandingan akurasi uji antar model")
    grafik(alt.Chart(tabel).mark_bar(color=NAVY, size=28).encode(
        x=alt.X("Model:N", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Akurasi Uji:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        tooltip=["Model", alt.Tooltip("Akurasi Uji:Q", format=".2%")]), latar=MINT)

elif menu == "Data":
    kepala("Jumlah sampel per angka")
    df = pd.DataFrame({"Angka": range(10), "Jumlah": d["distribusi"]})
    grafik(alt.Chart(df).mark_bar(color=NAVY).encode(
        x=alt.X("Angka:O", axis=alt.Axis(labelAngle=0)), y="Jumlah:Q",
        tooltip=["Angka", "Jumlah"]), latar=MINT)
    st.subheader("Rata-rata bentuk tiap angka")
    for i, kol in enumerate(st.columns(10)):
        kol.image(d["rata_rata"][i].reshape(28, 28).astype(np.uint8), caption=str(i), use_container_width=True)
    st.write("Tiap gambar berukuran 28×28 piksel (784 fitur), nilai 0–255, "
             "dinormalisasi ke rentang 0–1. Targetnya 10 kelas (angka 0–9).")

elif menu == "Evaluasi":
    st.subheader("Perbandingan model")
    persen = ["Akurasi CV", "Akurasi Uji", "Presisi", "Recall", "F1"]
    st.dataframe(tabel.style.format({c: "{:.2%}" for c in persen}), hide_index=True, use_container_width=True)
    nama = st.selectbox("Confusion matrix untuk model", list(d["cm"]))
    cm = d["cm"][nama]
    df = pd.DataFrame([(a, p, int(cm[a, p])) for a in range(10) for p in range(10)],
                      columns=["Aktual", "Prediksi", "Jumlah"])
    dasar = alt.Chart(df).encode(x=alt.X("Prediksi:O", axis=alt.Axis(labelAngle=0)), y="Aktual:O")
    grafik(dasar.mark_rect().encode(color=alt.Color("Jumlah:Q", scale=alt.Scale(range=["#fff", CORAL])))
           + dasar.mark_text(color=NAVY).encode(text="Jumlah:Q"), tinggi=420)
    kepala("Akurasi validasi ANN per epoch")
    df = pd.DataFrame({"Epoch": range(1, len(d["validasi"]) + 1), "Akurasi": d["validasi"]})
    grafik(alt.Chart(df).mark_line(color=CORAL, point=True).encode(
        x="Epoch:Q", y=alt.Y("Akurasi:Q", scale=alt.Scale(zero=False))))

else:
    nama = st.selectbox("Model", list(d["models"]))
    sumber = st.radio("Sumber gambar", ["Contoh data uji", "Unggah gambar"], horizontal=True)
    x, asli = None, None
    if sumber == "Contoh data uji":
        i = st.slider("Nomor contoh", 1, len(d["y_contoh"]), 1) - 1
        x, asli = d["X_contoh"][i].reshape(28, 28), d["y_contoh"][i]
    else:
        f = st.file_uploader("Foto atau gambar satu angka", type=["png", "jpg", "jpeg"])
        if f:
            x = siapkan(Image.open(f))
            if x is None:
                st.warning("Angka tidak terdeteksi. Gunakan gambar dengan tulisan yang lebih jelas.")
    if x is not None:
        model = d["models"][nama]
        data = x.reshape(1, -1).astype(float)
        pred = model.predict(data)[0]
        a, b = st.columns([1, 3])
        with a:
            st.image(x, caption="Masukan model (28×28)", width=180)
            kartu("Hasil prediksi", pred, f"Label asli: {asli}" if asli is not None else nama)
        with b:
            if hasattr(model, "predict_proba"):
                kepala("Probabilitas tiap angka")
                df = pd.DataFrame({"Angka": range(10), "Probabilitas": model.predict_proba(data)[0]})
                grafik(alt.Chart(df).mark_bar(color=NAVY).encode(
                    x=alt.X("Angka:O", axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("Probabilitas:Q", axis=alt.Axis(format="%"))), latar=MINT)
            else:
                st.info("SVM pada aplikasi ini tidak menghitung probabilitas.")