import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Segmen Rumah DIY", page_icon="🏠", layout="wide")

FITUR = ["price_num_log", "surface_area_num_log", "price_per_m2_log",
         "building_land_ratio", "bed", "bath", "carport"]
NAMA = ["Ekonomis", "Menengah", "Premium"]
WARNA = {"Ekonomis": "#2A9D8F", "Menengah": "#C97B14", "Premium": "#7B3F61"}
KOLOM = {"kecamatan": "Kecamatan", "kabupaten": "Kabupaten", "segmen": "Segmen",
         "price_num": "Harga (Rp)", "surface_area_num": "Luas tanah (m²)",
         "building_area_num": "Luas bangunan (m²)", "bed": "Kamar tidur",
         "bath": "Kamar mandi", "carport": "Carport"}

# Titik tengah PERKIRAAN tiap kecamatan/kawasan (lintang, bujur)
KOORDINAT = {
    "Ngaglik": (-7.718, 110.400), "Depok": (-7.762, 110.395), "Sleman": (-7.690, 110.345),
    "Kalasan": (-7.755, 110.470), "Mlati": (-7.740, 110.358), "Gamping": (-7.795, 110.320),
    "Ngemplak": (-7.705, 110.445), "Maguwoharjo": (-7.765, 110.425), "Banguntapan": (-7.825, 110.410),
    "Kasihan": (-7.830, 110.325), "Umbulharjo": (-7.815, 110.388), "Bantul": (-7.888, 110.330),
    "Godean": (-7.768, 110.295), "Purwomartani": (-7.750, 110.455), "Condong Catur": (-7.750, 110.408),
    "Sedayu": (-7.815, 110.265), "Jetis": (-7.780, 110.365), "Kaliurang": (-7.600, 110.425),
    "Berbah": (-7.805, 110.450), "Sewon": (-7.845, 110.362), "Wirobrajan": (-7.802, 110.350),
    "Prambanan": (-7.770, 110.495), "Gondokusuman": (-7.785, 110.383), "Kotagede": (-7.822, 110.400),
    "Sayegan": (-7.725, 110.300), "Mantrijeron": (-7.820, 110.358), "Sentolo": (-7.840, 110.220),
    "Kulonprogo": (-7.860, 110.160), "Pakem": (-7.665, 110.420), "Kraton": (-7.808, 110.362),
    "Plered": (-7.865, 110.408), "Cebongan": (-7.722, 110.330), "Tegalrejo": (-7.780, 110.350),
    "Pogung": (-7.760, 110.373), "Caturtunggal": (-7.772, 110.395), "Turi": (-7.650, 110.370),
    "Danurejan": (-7.792, 110.372), "Wonosari": (-7.965, 110.600), "Pajangan": (-7.875, 110.290),
    "Wates": (-7.858, 110.158), "Demangan": (-7.783, 110.390), "Seturan": (-7.767, 110.410),
    "Tempel": (-7.660, 110.320), "Gedong Tengen": (-7.792, 110.360), "Gondomanan": (-7.803, 110.368),
    "Moyudan": (-7.770, 110.245), "Pandak": (-7.910, 110.295), "Jombor": (-7.748, 110.362),
    "Piyungan": (-7.840, 110.460), "Imogiri": (-7.925, 110.385), "Nanggulan": (-7.770, 110.200),
    "Nologaten": (-7.770, 110.402), "Mergangsan": (-7.815, 110.374), "Minggir": (-7.725, 110.245),
    "Playen": (-7.940, 110.545), "Pakualaman": (-7.800, 110.376), "Sidoarum": (-7.772, 110.315),
    "Bambanglipuro": (-7.945, 110.320), "Karangmojo": (-7.950, 110.660),
}


def rupiah(x):
    if x >= 1e9:
        return f"Rp{x / 1e9:.2f} M".replace(".", ",")
    return f"Rp{x / 1e6:.0f} jt"


@st.cache_resource
def muat():
    df = pd.read_csv("rumah123_yogya_clean_new.csv")
    # Koreksi salah catat wilayah dari situs sumber
    salah = df["kecamatan"].isin(["Maguwoharjo", "Sleman"])
    df.loc[salah, "kabupaten"] = "Sleman"

    scaler = StandardScaler()
    X = scaler.fit_transform(df[FITUR])
    model = KMeans(n_clusters=3, n_init=10, random_state=42).fit(X)
    # Nomor cluster diberi nama berdasarkan urutan median harga
    urut = df.groupby(model.labels_)["price_num"].median().sort_values().index
    nama = dict(zip(urut, NAMA))
    df["segmen"] = [nama[i] for i in model.labels_]
    return df, X, scaler, model, nama


@st.cache_data
def evaluasi(X):
    baris = []
    for k in range(2, 11):
        m = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
        baris.append((k, m.inertia_, silhouette_score(X, m.labels_)))
    uji_k = pd.DataFrame(baris, columns=["k", "Inertia", "Silhouette"])

    label = {"K-Means": KMeans(3, n_init=10, random_state=42).fit_predict(X),
             "Hierarchical (Ward)": AgglomerativeClustering(3).fit_predict(X)}
    banding = pd.DataFrame([
        {"Algoritma": a, "Silhouette": silhouette_score(X, l),
         "Davies-Bouldin": davies_bouldin_score(X, l),
         "Calinski-Harabasz": calinski_harabasz_score(X, l)}
        for a, l in label.items()])
    return uji_k, banding


df, X, scaler, model, nama = muat()


def saring():
    st.sidebar.header("Filter")
    kab = st.sidebar.multiselect("Kabupaten", sorted(df["kabupaten"].unique()))
    d = df[df["kabupaten"].isin(kab)] if kab else df
    kec = st.sidebar.multiselect("Kecamatan", sorted(d["kecamatan"].unique()))
    d = d[d["kecamatan"].isin(kec)] if kec else d
    seg = st.sidebar.multiselect("Segmen", NAMA)
    d = d[d["segmen"].isin(seg)] if seg else d
    lo, hi = float(df["price_num"].min() / 1e6), float(df["price_num"].max() / 1e6)
    a, b = st.sidebar.slider("Harga (juta Rp)", lo, hi, (lo, hi))
    return d[d["price_num"].between(a * 1e6 - 1, b * 1e6 + 1)]


def banner(judul, isi):
    st.markdown(f"""<div style="background:linear-gradient(110deg,#123C4A,#2A9D8F);
    padding:24px 28px;border-radius:14px;margin-bottom:16px;color:white">
    <div style="font-size:2rem;font-weight:700">{judul}</div><div>{isi}</div></div>""",
                unsafe_allow_html=True)


def peta_jogja(d):
    st.subheader("Persebaran di Jogja")
    mode = st.radio("Warnai berdasarkan", ["Segmen terbanyak", "Median harga"], horizontal=True)
    g = d.groupby("kecamatan").agg(jumlah=("price_num", "size"), median=("price_num", "median"),
                                   dominan=("segmen", lambda x: x.mode().iat[0]))
    porsi = pd.crosstab(d["kecamatan"], d["segmen"]).reindex(columns=NAMA, fill_value=0)
    g = g.join(porsi).reset_index()
    g = g[g["kecamatan"].isin(KOORDINAT)]
    g["lat"] = [KOORDINAT[k][0] for k in g["kecamatan"]]
    g["lon"] = [KOORDINAT[k][1] for k in g["kecamatan"]]
    g["Median harga"] = g["median"].map(rupiah)
    g["Harga (M)"] = g["median"] / 1e9

    opsi = dict(lat="lat", lon="lon", size="jumlah", size_max=40, zoom=10, height=560,
                center={"lat": -7.79, "lon": 110.37}, hover_name="kecamatan",
                hover_data={"jumlah": True, "Median harga": True, "Ekonomis": True,
                            "Menengah": True, "Premium": True, "lat": False, "lon": False,
                            "Harga (M)": False, "dominan": False},
                map_style="carto-positron")
    if mode == "Segmen terbanyak":
        fig = px.scatter_map(g, color="dominan", color_discrete_map=WARNA,
                             category_orders={"dominan": NAMA}, labels={"dominan": "Segmen"}, **opsi)
    else:
        fig = px.scatter_map(g, color="Harga (M)", color_continuous_scale="Turbo", **opsi)
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0))
    st.plotly_chart(fig, config={"scrollZoom": True})
    st.caption("Ukuran lingkaran = jumlah listing. Posisi adalah titik tengah perkiraan "
               "kecamatan atau kawasan, bukan alamat rumah.")


def peta_segmen():
    d = saring()
    banner("Segmen rumah di Jogja", f"{len(d):,} listing sesuai filter, dari rumah123.com")
    if d.empty:
        st.info("Tidak ada rumah yang cocok. Longgarkan filter di samping.")
        return
    for kolom, n in zip(st.columns(3), NAMA):
        x = d[d["segmen"] == n]
        harga = rupiah(x["price_num"].median()) if len(x) else "-"
        kolom.markdown(f"""<div style="background:{WARNA[n]};color:white;padding:16px 20px;
        border-radius:12px;margin-bottom:12px"><b>{n}</b>
        <div style="font-size:2rem;font-weight:700">{harga}</div>
        median harga, {len(x):,} rumah</div>""", unsafe_allow_html=True)

    peta_jogja(d)
    kiri, kanan = st.columns(2)
    fig = px.scatter(d, x="surface_area_num", y="price_num", color="segmen",
                     color_discrete_map=WARNA, category_orders={"segmen": NAMA},
                     hover_data=["kecamatan"], labels=KOLOM, log_x=True, log_y=True,
                     title="Luas tanah dan harga (skala log)")
    kiri.plotly_chart(fig)

    top = d["kecamatan"].value_counts().head(10).index
    hitung = d[d["kecamatan"].isin(top)].groupby(["kecamatan", "segmen"]).size().reset_index(name="Jumlah")
    fig = px.bar(hitung, x="Jumlah", y="kecamatan", color="segmen", color_discrete_map=WARNA,
                 category_orders={"segmen": NAMA, "kecamatan": list(top)}, labels=KOLOM,
                 title="Komposisi segmen di kecamatan teratas")
    kanan.plotly_chart(fig)


def kartu(warna, atas, besar, bawah):
    st.markdown(f"""<div style="background:{warna};color:white;padding:14px 18px;border-radius:12px;
    margin-bottom:12px"><b>{atas}</b><div style="font-size:1.7rem;font-weight:700">{besar}</div>
    {bawah}</div>""", unsafe_allow_html=True)


def daftar_kartu(d):
    for i in range(0, len(d), 3):
        for kolom, r in zip(st.columns(3), d.iloc[i:i + 3].itertuples()):
            with kolom:
                kartu(WARNA[r.segmen], f"📍 {r.kecamatan}, {r.kabupaten}", rupiah(r.price_num),
                      f"🛏️ {r.bed:.0f} 🛁 {r.bath:.0f} 🚗 {r.carport:.0f}<br>"
                      f"Tanah {r.surface_area_num:.0f} m², bangunan {r.building_area_num:.0f} m²<br>"
                      f"Segmen {r.segmen}")


def cari_rumah():
    d = saring()
    banner("🔎 Cari rumah", "Atur filter di samping, lalu pilih kebutuhan kamar dan urutannya")
    a, b = st.columns(2)
    min_kt = a.slider("Minimal kamar tidur", 1, int(df["bed"].max()), 1)
    urutan = b.selectbox("Urutkan", ["Termurah", "Termahal", "Tanah terluas"])
    kol, naik = {"Termurah": ("price_num", True), "Termahal": ("price_num", False),
                 "Tanah terluas": ("surface_area_num", False)}[urutan]
    d = d[d["bed"] >= min_kt].sort_values(kol, ascending=naik)
    if d.empty:
        st.info("Tidak ada rumah yang cocok. Longgarkan filternya.")
        return
    for kolom, (label, nilai) in zip(st.columns(3), [
            ("Rumah ditemukan", f"{len(d):,}"), ("Median harga", rupiah(d["price_num"].median())),
            ("Median luas tanah", f"{d['surface_area_num'].median():.0f} m²")]):
        kolom.metric(label, nilai, border=True)
    st.subheader("6 pilihan teratas")
    daftar_kartu(d.head(6))
    st.subheader("Semua hasil")
    tabel = d[list(KOLOM)]
    st.dataframe(tabel.rename(columns=KOLOM), hide_index=True, column_config={
        "Harga (Rp)": st.column_config.NumberColumn(format="localized")})
    st.download_button("⬇️ Unduh hasil (CSV)", tabel.to_csv(index=False), "hasil_cari.csv", "text/csv")


def cek_segmen():
    banner("🏷️ Cek segmen rumah", "Isi data rumah, segmennya langsung keluar")
    batas = lambda v, c: float(np.clip(v, df[c].min(), df[c].max()))
    with st.container(border=True):
        a, b = st.columns(2)
        harga = a.number_input("Harga (juta Rp)", 230.0, 10000.0, 1000.0, 50.0) * 1e6
        tanah = a.number_input("Luas tanah (m²)", 60.0, 999.0, 120.0)
        bangunan = a.number_input("Luas bangunan (m²)", 30.0, 626.0, 100.0)
        bed = b.slider("Kamar tidur", 1, 8, 3)
        bath = b.slider("Kamar mandi", 1, 7, 2)
        carport = b.slider("Carport", 0, 4, 1)

    # Sama seperti data latih: harga per m² dihitung dari luas BANGUNAN
    baru = pd.DataFrame([{
        "price_num_log": np.log(harga),
        "surface_area_num_log": np.log(tanah),
        "price_per_m2_log": np.log(batas(harga / bangunan, "price_per_m2")),
        "building_land_ratio": batas(bangunan / tanah, "building_land_ratio"),
        "bed": bed, "bath": bath, "carport": carport}])
    z = scaler.transform(baru[FITUR])
    hasil = nama[model.predict(z)[0]]
    kartu(WARNA[hasil], "Rumah ini masuk segmen", hasil, f"Harga {rupiah(harga)}")

    med = df[df["segmen"] == hasil][["price_num", "surface_area_num", "building_area_num"]].median()
    for kolom, label, nilai, m in zip(st.columns(3), ["Harga", "Luas tanah", "Luas bangunan"],
                                      [harga, tanah, bangunan], med):
        kolom.metric(label + " vs median segmen", f"{(nilai / m - 1) * 100:+.0f}%", border=True)
    st.caption("Batas antar segmen tidak tegas, jadi rumah di perbatasan bisa mirip dua segmen.")
    st.subheader("Rumah paling mirip di data")
    daftar_kartu(df.iloc[np.argsort(np.linalg.norm(X - z, axis=1))[:3]])


def tentang_model():
    banner("🧠 Tentang model", "K-Means, 3 cluster, 7 fitur yang sudah distandardisasi")
    uji_k, banding = evaluasi(X)
    t1, t2, t3 = st.tabs(["Profil segmen", "Jumlah cluster", "Perbandingan algoritma"])
    kol = ["price_num", "price_per_m2", "surface_area_num", "building_area_num", "bed", "bath", "carport"]
    med = df.groupby("segmen")[kol].median().reindex(NAMA)
    with t1:
        for kolom, n in zip(st.columns(3), NAMA):
            jml = (df["segmen"] == n).sum()
            with kolom:
                kartu(WARNA[n], n, f"{jml / len(df):.1%}".replace(".", ","), f"{jml:,} rumah")
        # Tiap fitur dibagi nilai terbesarnya agar bisa dibandingkan
        rel = (med / med.max()).rename(columns={**KOLOM, "price_per_m2": "Harga per m²"})
        panjang = rel.reset_index().melt("segmen", var_name="Fitur", value_name="Skor")
        fig = px.line_polar(panjang, r="Skor", theta="Fitur", color="segmen", line_close=True,
                            color_discrete_map=WARNA, range_r=[0, 1])
        fig.update_traces(fill="toself")
        st.plotly_chart(fig)
        st.caption("Median tiap segmen, relatif terhadap segmen tertinggi (1 = tertinggi).")
        st.dataframe(med.rename(columns={**KOLOM, "price_per_m2": "Harga per m² bangunan (Rp)"}))
    with t2:
        for kolom, y, judul in zip(st.columns(2), ["Inertia", "Silhouette"], ["Elbow", "Silhouette score"]):
            fig = px.line(uji_k, x="k", y=y, markers=True, title=judul)
            fig.add_vline(x=3, line_dash="dash", annotation_text="k = 3 dipilih")
            kolom.plotly_chart(fig)
        st.info("k = 2 punya silhouette tertinggi, tetapi terlalu kasar. k = 3 memberi 3 segmen "
                "yang lebih berguna.")
    with t3:
        for kolom, m in zip(st.columns(3), ["Silhouette", "Davies-Bouldin", "Calinski-Harabasz"]):
            kolom.plotly_chart(px.bar(banding, x="Algoritma", y=m, color="Algoritma", title=m)
                               .update_layout(showlegend=False))
        st.caption("Silhouette dan Calinski-Harabasz: makin tinggi makin baik. "
                   "Davies-Bouldin: makin rendah makin baik.")


st.navigation([
    st.Page(peta_segmen, title="Peta segmen", default=True),
    st.Page(cari_rumah, title="Cari rumah"),
    st.Page(cek_segmen, title="Cek segmen rumah"),
    st.Page(tentang_model, title="Tentang model"),
]).run()
