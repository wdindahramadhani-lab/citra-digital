import base64
import io
from pathlib import Path

import cv2
import joblib
import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from skimage.feature import local_binary_pattern, graycomatrix, graycoprops

DASAR = Path(__file__).parent  # semua file satu folder dengan app.py

st.set_page_config(page_title="Klasifikasi Motif Tenun Buton & Muna", page_icon="🧵", layout="wide")
JUDUL = "Sistem Klasifikasi Motif Tenun Buton dan Muna Menggunakan Fitur LBP, GLCM, dan HSV Berbasis SVM"

# Konstanta harus sama dengan notebook pelatihan
IMG_SIZE = 256
SUDUT = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
JARAK = [1, 2, 4]
PROPS = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]
LBP_MULTI = [(8, 1), (16, 2), (24, 3)]
BIN_H, BIN_S = 12, 8

DIM_LBP = sum(P + 2 for P, _ in LBP_MULTI)
DIM_GLCM = len(PROPS) * len(JARAK) * len(SUDUT)
DIM_WARNA = 6 + BIN_H + BIN_S
DIM_TOTAL = DIM_LBP + DIM_GLCM + DIM_WARNA


# ---------------------------------------------------------------- model
@st.cache_resource
def muat_model():
    return joblib.load(DASAR / "model_tenun_final.pkl")


def info_model():
    try:
        paket = muat_model()
        return {"kelas": list(paket["KELAS"]), "model": type(paket["model"]).__name__}
    except Exception:
        return {"kelas": [], "model": "-"}


# ---------------------------------------------------------------- citra
def muat_rgb(file):
    img = Image.open(file)
    img.draft("RGB", (IMG_SIZE * 2, IMG_SIZE * 2))
    img = ImageOps.exif_transpose(img).convert("RGB")
    img = ImageOps.fit(img, (IMG_SIZE, IMG_SIZE), method=Image.Resampling.LANCZOS)
    return np.asarray(img, dtype=np.uint8)


def praproses(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return gray, cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)


def ke_url(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def normal_8bit(peta):
    return (peta / max(peta.max(), 1) * 255).astype(np.uint8)


# ---------------------------------------------------------------- fitur
def lbp(gray, P, R):
    peta = local_binary_pattern(gray, P=P, R=R, method="uniform")
    h = np.histogram(peta.ravel(), bins=P + 2, range=(0, P + 2))[0].astype(float)
    return peta, h / (h.sum() + 1e-7)


def glcm(gray):
    q = (gray // 8).astype(np.uint8)  # 32 level
    g = graycomatrix(q, distances=JARAK, angles=SUDUT, levels=32, symmetric=True, normed=True)
    return g, np.concatenate([graycoprops(g, p).ravel() for p in PROPS])


def fitur_warna(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    f = []
    for c in range(3):
        f += [hsv[..., c].mean() / 255, hsv[..., c].std() / 255]
    h = np.histogram(hsv[..., 0], bins=BIN_H, range=(0, 180))[0].astype(float)
    s = np.histogram(hsv[..., 1], bins=BIN_S, range=(0, 256))[0].astype(float)
    return np.concatenate([f, h / (h.sum() + 1e-7), s / (s.sum() + 1e-7)])


def ekstrak(rgb):
    gray, kontras = praproses(rgb)
    peta8, h8 = lbp(kontras, 8, 1)
    hist_lbp = [h8] + [lbp(kontras, P, R)[1] for P, R in LBP_MULTI[1:]]
    _, v_glcm = glcm(kontras)
    vektor = np.concatenate(hist_lbp + [v_glcm, fitur_warna(rgb)])
    return {
        "vektor": vektor,
        "gray": gray,
        "kontras": kontras,
        "peta_lbp": normal_8bit(peta8),
        "glcm": v_glcm.reshape(len(PROPS), -1).mean(axis=1),
    }


def prediksi(vektor):
    paket = muat_model()
    x = np.nan_to_num(vektor[None, :])[:, paket["KOLOM_EXT"][paket["best_ext"]]]
    model = paket["model"]
    kelas = paket["KELAS"][int(model.predict(x)[0])]
    return kelas, np.ravel(model.decision_function(x)).astype(float)


def keyakinan(d):
    """(persen keyakinan, skor/margin) - perkiraan dari decision_function."""
    if d.size == 1:
        p = 1 / (1 + np.exp(-d[0]))
        return round(float(max(p, 1 - p)) * 100, 1), float(d[0])
    e = np.exp(d - d.max())
    p = e / e.sum()
    urut = np.sort(d)
    return round(float(p.max()) * 100, 1), float(urut[-1] - urut[-2])


# ---------------------------------------------------------------- ringkasan warna
def nama_warna(h, s, v):
    if v < 15:
        return "Hitam"
    if s < 12:
        return "Putih" if v > 85 else "Abu-abu"
    batas = [(15, "Merah"), (45, "Jingga"), (70, "Kuning"), (165, "Hijau"),
             (200, "Cyan"), (260, "Biru"), (290, "Ungu"), (345, "Merah muda")]
    for b, n in batas:
        if h < b:
            return n
    return "Merah"


def ringkas_hsv(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    rad = hsv[..., 0].astype(float) * np.pi / 90
    h = float(np.degrees(np.arctan2(np.sin(rad).mean(), np.cos(rad).mean())) % 360)
    s = float(hsv[..., 1].mean()) / 255 * 100
    v = float(hsv[..., 2].mean()) / 255 * 100
    hist = np.histogram(hsv[..., 0], bins=BIN_H, range=(0, 180))[0].astype(float)
    hist = hist / hist.sum() * 100
    tinggi = hist.max() or 1
    lebar = 360 / BIN_H
    return {
        "h": round(h), "s": round(s, 1), "v": round(v, 1), "nama": nama_warna(h, s, v),
        "hist": [{"deg": int((i + 0.5) * lebar), "persen": round(float(p), 1),
                  "tinggi": max(round(float(p) / tinggi * 100), 3)} for i, p in enumerate(hist)],
    }


def warna_dominan(rgb, k=4):
    kecil = cv2.resize(rgb, (64, 64)).reshape(-1, 3).astype(np.float32)
    kriteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    cv2.setRNGSeed(0)
    _, label, pusat = cv2.kmeans(kecil, k, None, kriteria, 3, cv2.KMEANS_PP_CENTERS)
    jumlah = np.bincount(label.ravel(), minlength=k)
    return [{"hex": "#%02x%02x%02x" % tuple(int(c) for c in pusat[i]),
             "persen": round(float(jumlah[i] / jumlah.sum() * 100), 1)}
            for i in np.argsort(-jumlah) if jumlah[i] > 0]


def ringkas_tekstur(rata):
    p = dict(zip(PROPS, rata))
    return [("Kontras", round(float(p["contrast"]), 2)),
            ("Homogenitas", round(float(p["homogeneity"]), 3)),
            ("Energi", round(float(p["energy"]), 3)),
            ("Korelasi", round(float(p["correlation"]), 3))]


# ---------------------------------------------------------------- CSS (sama dengan style.css)
CSS = """<style>
.stApp {background:#fff; color:#2e1065; font-family:"Poppins","Segoe UI",sans-serif;}
[data-testid="stHeader"] {background:transparent;}
.block-container {max-width:1150px; padding-top:2rem;}
[data-testid="stMain"] h1, [data-testid="stMain"] h2, [data-testid="stMain"] p,
[data-testid="stMain"] li, [data-testid="stMain"] label {color:#2e1065;}

/* sidebar = nav */
[data-testid="stSidebar"] {background:linear-gradient(180deg,#2e1065,#6d28d9 55%,#a855f7);}
[data-testid="stSidebar"] h2 {color:#fff !important; font-size:1.1rem;}
[data-testid="stSidebar"] button {justify-content:flex-start; background:transparent; border:0; font-weight:700; border-radius:10px;}
[data-testid="stSidebar"] button, [data-testid="stSidebar"] button p {color:#fff !important;}
[data-testid="stSidebar"] button > div {justify-content:flex-start;}
[data-testid="stSidebar"] button:hover {background:#ffffff26;}
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] {background:linear-gradient(90deg,#f0abfc,#c4b5fd);}
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] p {color:#2e1065 !important;}

/* tombol utama */
[data-testid="stMain"] [data-testid="stBaseButton-primary"] {background:linear-gradient(90deg,#7c3aed,#d946ef); border:0; border-radius:30px; box-shadow:0 8px 20px #a21caf55;}
[data-testid="stMain"] [data-testid="stBaseButton-primary"] p {color:#fff !important; font-weight:700;}

/* beranda */
.st-key-hero {min-height:480px; justify-content:center; padding:30px 6%; border-radius:20px; background-color:#4c1d95; background-size:cover; background-position:center; box-shadow:0 18px 40px #6d28d955;}
.judul-hero {color:#fff; text-align:center; text-transform:uppercase; font-weight:800; line-height:1.4; font-size:clamp(1.3rem,2.6vw,2.2rem); text-shadow:0 2px 8px #000; max-width:850px; margin:0 auto;}
.sub-hero {color:#fff; text-align:center; letter-spacing:4px; font-weight:600; text-transform:uppercase; margin:12px 0; text-shadow:0 2px 8px #000;}
.kartu {display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:15px; margin-top:16px;}
.kartu div {padding:22px; border-radius:20px; text-align:center; color:#fff; background:linear-gradient(90deg,#6d28d9,#c026d3); box-shadow:0 8px 22px #6d28d926;}
.kartu b {display:block; font-size:2rem;}
.tengah {text-align:center; margin-top:36px; font-size:1.4rem; font-weight:700;}
.alur {display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:16px;}
.alur div {padding:22px; border-radius:18px; background:#faf5ff; border-top:5px solid #a855f7; text-align:center; font-size:.9rem; box-shadow:0 8px 22px #6d28d926;}
.alur span {display:block; font-size:2.2rem;}
.alur b {display:block; margin:6px 0; font-size:1rem;}

/* judul halaman */
h1.judul {margin:0 0 20px; font-weight:800; font-size:clamp(1.6rem,3vw,2.2rem); color:#2e1065;}
.tag-hsv {display:inline-block; vertical-align:middle; margin-left:8px; padding:5px 16px; border-radius:999px; font-size:.42em; font-weight:700; letter-spacing:.5px; color:#fff; background:linear-gradient(90deg,#7c3aed,#d946ef);}
.kosong {margin-top:24px; text-align:center; color:#6d28d9;}

/* uploader */
[data-testid="stFileUploader"] section {border:2px dashed #a855f7; border-radius:16px; background:#faf5ff;}
[data-testid="stFileUploader"] section, [data-testid="stFileUploader"] section span,
[data-testid="stFileUploader"] section small, [data-testid="stFileUploaderFile"] * {color:#2e1065 !important;}
[data-testid="stFileUploader"] button {background:#e9d5ff !important; border:0 !important; border-radius:20px !important;}
[data-testid="stFileUploader"] button, [data-testid="stFileUploader"] button p, [data-testid="stFileUploader"] button span {color:#4c1d95 !important; font-weight:600;}
[data-testid="stFileUploader"] button:hover {background:#d8b4fe !important;}

/* kartu hasil */
.hasil-grid {display:grid; grid-template-columns:1fr; gap:24px; margin-top:24px; align-items:start;}
.kartu-hasil {display:flex; flex-wrap:wrap; gap:24px; align-items:flex-start; padding:20px; border-radius:24px; background:#faf5ff; box-shadow:0 10px 30px #7c3aed1f;}
.kartu-hasil.gagal {background:#fef3c7; color:#92400e;}
.kolom-kiri {flex:0 0 260px; max-width:100%; margin:0 auto;}
.kolom-kanan {flex:1 1 420px; min-width:0; display:grid; grid-template-columns:repeat(auto-fit,minmax(240px,1fr)); gap:20px 24px;}
.foto-utama {display:block; width:100%; border-radius:18px;}
.nama-file {margin:10px 0 8px; text-align:center; overflow-wrap:anywhere;}
.badge-kelas {display:block; width:fit-content; margin:0 auto 14px; padding:8px 22px; border-radius:999px; background:#6d28d9; color:#fff; font-weight:700;}
.bar-yakin {height:10px; border-radius:999px; background:#e9d5ff; overflow:hidden;}
.bar-isi {height:100%; border-radius:999px; background:linear-gradient(90deg,#7c3aed,#d946ef);}
.ket-yakin {display:block; margin-top:6px; text-align:center; color:#6d28d9; font-size:.8rem;}
.peringatan {margin-top:10px; padding:8px 12px; border-radius:10px; background:#fef3c7; color:#92400e; font-size:.85rem;}
.kartu-hasil h4 {margin:0 0 8px; color:#4c1d95; font-size:1rem;}
.ket {display:block; margin-top:6px; color:#6d28d9; font-size:.8rem;}
.hsv-row, .tekstur {display:flex; gap:8px;}
.hsv-row span, .tekstur span {flex:1; padding:6px 4px; border-radius:10px; background:#ede9fe; text-align:center; font-weight:600; font-size:.9rem;}
.hsv-row small, .tekstur small {display:block; font-weight:400; font-size:.7rem; color:#6d28d9;}
.tekstur {flex-wrap:wrap;}
.tekstur span {flex:1 1 40%;}
.palet {display:flex; height:34px; border-radius:10px; overflow:hidden;}
.palet-ket {display:flex; flex-wrap:wrap; gap:4px 12px; margin-top:6px; font-size:.72rem; color:#6d28d9;}
.hue-chart {display:flex; align-items:flex-end; gap:3px; height:70px;}
.hue-bar {flex:1; min-height:2px; border-radius:4px 4px 0 0;}
.hue-skala {display:flex; justify-content:space-between; margin-top:3px; font-size:.68rem; color:#6d28d9;}
.mini-row {display:flex; gap:10px;}
.mini-row div {flex:1; text-align:center; font-size:.8rem;}
.mini-row img {display:block; width:100%; margin-bottom:4px; border-radius:10px;}

/* galeri fitur */
.galeri {display:flex; flex-wrap:wrap; gap:16px; margin-top:20px;}
.galeri figure {width:260px; margin:0; padding:12px; border-radius:18px; background:#faf5ff; text-align:center; box-shadow:0 8px 22px #6d28d926;}
.galeri figure img {width:100%; border-radius:14px;}
.galeri figcaption {padding-top:8px;}
.galeri figcaption b {display:inline-block; margin-top:6px; padding:5px 16px; border-radius:20px; background:#6d28d9; color:#fff;}
.galeri figcaption small {color:#6d28d9;}

/* tentang */
.paragraf {line-height:1.7; max-width:75ch;}
.paragraf.kecil {margin-top:20px; font-size:.9rem; color:#6d28d9;}
.gulir {overflow-x:auto; border-radius:14px; box-shadow:0 6px 18px #6d28d91f;}
.tabel {border-collapse:collapse; width:100%;}
.tabel th {background:#6d28d9; color:#fff;}
.tabel th, .tabel td {padding:10px; border-bottom:1px solid #e9d5ff; text-align:left; vertical-align:top;}
</style>"""


def html(s):
    st.markdown(s, unsafe_allow_html=True)


def latar_hero():
    gelap = "linear-gradient(#1a0b3bb3,#2e106599)"
    foto = DASAR / "images.jpg"
    if foto.is_file():
        data = base64.b64encode(foto.read_bytes()).decode()
        return f"{gelap}, url(data:image/jpeg;base64,{data})"
    return gelap


def pindah(menu):
    st.session_state.menu = menu


# ---------------------------------------------------------------- halaman
def halaman_beranda():
    info = info_model()
    html(f"<style>.st-key-hero {{background-image:{latar_hero()};}}</style>")
    with st.container(key="hero"):
        html(f'<div class="judul-hero">{JUDUL}</div><div class="sub-hero">Berbasis Web</div>')
        tengah = st.columns([1, 1, 1])[1]
        tengah.button("Mulai Klasifikasi ➜", on_click=pindah, args=("🔍 Klasifikasi",),
                      type="primary", use_container_width=True)
    html(f"""<div class="kartu"><div><b>5.011</b>Citra Dataset</div>
<div><b>{len(info['kelas']) or 2}</b>Kelas Motif</div>
<div><b>78,88%</b>Akurasi</div>
<div><b>{DIM_TOTAL}</b>Dimensi Fitur</div></div>
<div class="tengah">Cara kerja</div>
<div class="alur">
<div><span>📷</span><b>Unggah foto</b>Foto kain tenun dipotong dan diubah ke ukuran 256×256.</div>
<div><span>🎚️</span><b>Praproses</b>Citra diubah ke abu-abu lalu kontrasnya dipertegas dengan CLAHE.</div>
<div><span>🧬</span><b>Ekstraksi fitur</b>Tekstur diukur dengan LBP dan GLCM, warna dengan HSV.</div>
<div><span>🏷️</span><b>Klasifikasi</b>Model memilih kelas motif beserta tingkat keyakinannya.</div>
</div>""")


def kartu_hasil(nama, rgb):
    try:
        e = ekstrak(rgb)
        kelas, d = prediksi(e["vektor"])
    except Exception:
        return gagal(nama)
    yakin, skor = keyakinan(d)
    hsv, warna, tekstur = ringkas_hsv(rgb), warna_dominan(rgb), ringkas_tekstur(e["glcm"])
    ragu = ('<div class="peringatan">⚠️ Hasil kurang yakin. Coba foto yang lebih dekat dan terang.</div>'
            if abs(skor) < 0.3 else "")
    palet = "".join(f'<div style="background:{w["hex"]};flex:{w["persen"]}" title="{w["hex"]} ({w["persen"]}%)"></div>'
                    for w in warna)
    palet_ket = "".join(f'<span>{w["hex"]} · {w["persen"]}%</span>' for w in warna)
    hue = "".join(f'<div class="hue-bar" title="{b["deg"]}°: {b["persen"]}%" '
                  f'style="height:{b["tinggi"]}%;background:hsl({b["deg"]},80%,50%)"></div>' for b in hsv["hist"])
    tkt = "".join(f"<span><small>{n}</small>{v}</span>" for n, v in tekstur)
    return f"""<article class="kartu-hasil">
<div class="kolom-kiri">
<img class="foto-utama" src="{ke_url(rgb)}" alt="{nama}">
<div class="nama-file">{nama}</div>
<div class="badge-kelas">{kelas}</div>
<div class="bar-yakin"><div class="bar-isi" style="width:{yakin}%"></div></div>
<small class="ket-yakin">Keyakinan {yakin}% · skor {round(skor, 3)}</small>{ragu}
</div>
<div class="kolom-kanan">
<div><h4>Warna (HSV)</h4>
<div class="hsv-row"><span><small>Hue</small>{hsv['h']}°</span><span><small>Saturasi</small>{hsv['s']}%</span><span><small>Value</small>{hsv['v']}%</span></div>
<small class="ket">Warna rata-rata: <b>{hsv['nama']}</b></small></div>
<div><h4>Warna dominan</h4>
<div class="palet">{palet}</div><div class="palet-ket">{palet_ket}</div></div>
<div><h4>Sebaran hue</h4>
<div class="hue-chart">{hue}</div>
<div class="hue-skala"><span>0°</span><span>180°</span><span>360°</span></div></div>
<div><h4>Tekstur (GLCM)</h4>
<div class="tekstur">{tkt}</div></div>
<div><h4>Tahap praproses</h4>
<div class="mini-row"><div><img src="{ke_url(e['kontras'])}" alt="CLAHE"><small>CLAHE</small></div>
<div><img src="{ke_url(e['peta_lbp'])}" alt="LBP"><small>LBP</small></div></div></div>
</div>
</article>"""


def gagal(nama):
    return (f'<div class="kartu-hasil gagal"><b>{nama}</b>'
            '<p>Gambar tidak bisa dibaca. Coba file JPG atau PNG lain.</p></div>')


def halaman_klasifikasi():
    html('<h1 class="judul">Klasifikasi Motif <span class="tag-hsv">LBP · GLCM · HSV</span></h1>')
    files = st.file_uploader("Pilih satu atau beberapa foto kain tenun",
                             type=["jpg", "jpeg", "png", "webp", "bmp"], accept_multiple_files=True)
    if not files:
        html('<p class="kosong">Pilih foto kain tenun. Bisa lebih dari satu foto sekaligus.</p>')
        return
    kartu = []
    with st.spinner("Memproses..."):
        for f in files:
            try:
                rgb = muat_rgb(f)
            except Exception:
                kartu.append(gagal(f.name))
                continue
            kartu.append(kartu_hasil(f.name, rgb))
    html('<div class="hasil-grid">' + "".join(kartu) + "</div>")


def halaman_fitur():
    html('<h1 class="judul">Visualisasi Fitur <span class="tag-hsv">LBP · GLCM · HSV</span></h1>')
    file = st.file_uploader("Unggah satu foto", type=["jpg", "jpeg", "png", "webp", "bmp"])
    if not file:
        html('<p class="kosong">Pilih satu foto untuk melihat tiap tahap pengolahan citra dan saluran warna HSV-nya.</p>')
        return
    try:
        rgb = muat_rgb(file)
        gray, kontras = praproses(rgb)
        peta = normal_8bit(lbp(kontras, 8, 1)[0])
        h, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
        penuh = np.full_like(h, 255)
        hue = cv2.cvtColor(cv2.merge([h, penuh, penuh]), cv2.COLOR_HSV2RGB)
    except Exception:
        st.error("Gambar gagal dibaca. Coba file JPG atau PNG lain.")
        return
    item = [("Asli", rgb, f"{IMG_SIZE}×{IMG_SIZE} piksel"),
            ("Grayscale", gray, "Dasar untuk fitur tekstur"),
            ("CLAHE", kontras, "Kontras lokal dipertegas"),
            ("LBP", peta, "Pola tekstur lokal (8, 1)"),
            ("Hue", hue, "Rona warna, tanpa kecerahan"),
            ("Saturation", s, "Terang = warna pekat"),
            ("Value", v, "Terang = warna cerah")]
    html('<div class="galeri">' + "".join(
        f'<figure><img src="{ke_url(g)}" alt="{n}"><figcaption><b>{n}</b><br><small>{k}</small></figcaption></figure>'
        for n, g, k in item) + "</div>")


def halaman_tentang():
    info = info_model()
    kelas = f"Kelas yang dikenali: {', '.join(info['kelas'])}." if info["kelas"] else ""
    lbp_txt = ", ".join(f"(P={P}, R={R})" for P, R in LBP_MULTI)
    html(f"""<h1 class="judul">Tentang</h1>
<p class="paragraf">Aplikasi ini mengenali motif tenun Buton dan Muna dari foto. Foto diseragamkan ke
{IMG_SIZE}×{IMG_SIZE} piksel, diolah menjadi {DIM_TOTAL} angka fitur tekstur dan warna,
lalu dibaca oleh model <b>{info['model']}</b>. {kelas}</p>
<div class="gulir"><table class="tabel">
<thead><tr><th>Fitur</th><th>Yang diukur</th><th>Pengaturan</th><th>Dimensi</th></tr></thead>
<tbody>
<tr><td><b>LBP</b></td><td>Pola tekstur lokal di sekitar tiap piksel</td><td>{lbp_txt}</td><td>{DIM_LBP}</td></tr>
<tr><td><b>GLCM</b></td><td>{', '.join(PROPS)}</td><td>Jarak {', '.join(map(str, JARAK))} · 4 sudut · 32 level abu-abu</td><td>{DIM_GLCM}</td></tr>
<tr><td><b>HSV</b></td><td>Rata-rata dan sebaran hue, saturasi, value</td><td>Histogram hue {BIN_H} bin, saturasi {BIN_S} bin</td><td>{DIM_WARNA}</td></tr>
</tbody></table></div>
<p class="paragraf kecil">Tingkat keyakinan di halaman klasifikasi dihitung dari skor keputusan model. Nilainya
perkiraan, bukan probabilitas yang sudah dikalibrasi. Model memakai kolom fitur yang
dipilih saat pelatihan, jadi tidak semua dari {DIM_TOTAL} fitur selalu dipakai.</p>""")


MENU = {"🏠 Beranda": halaman_beranda, "🔍 Klasifikasi": halaman_klasifikasi,
        "🧪 Visualisasi Fitur": halaman_fitur, "ℹ️ Tentang": halaman_tentang}

html(CSS)
st.session_state.setdefault("menu", "🏠 Beranda")
st.sidebar.header("🧵 Tenun Buton & Muna")
for nama in MENU:
    st.sidebar.button(nama, key=nama, on_click=pindah, args=(nama,), use_container_width=True,
                      type="primary" if st.session_state.menu == nama else "secondary")
MENU[st.session_state.menu]()
