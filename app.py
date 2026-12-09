import csv
import html
import io
import logging
import os
from pathlib import Path

import streamlit as st
from PIL import Image, UnidentifiedImageError

from inference import Predictor, bundle_status
from bootstrap import ensure_bundle
from batch_ui import render_batch

st.set_page_config(page_title='Ulasan Fashion · Analisis Sentimen', page_icon='💬', layout='wide')
st.markdown('''<style>
:root{--ink:#101b38;--muted:#64748b;--teal:#008d80;--line:#dbe2ed}
.stApp{background:#f7f9fc;color:var(--ink)}
.block-container{max-width:1440px;padding-top:6rem;padding-bottom:1.5rem}
[data-testid="stSidebar"]{background:#edf2f7;border-right:1px solid #e0e6ef}
h1,h2,h3{color:var(--ink);letter-spacing:-.035em}
h1{font-size:2.65rem!important;font-weight:800!important;line-height:1.12!important}
h2{font-size:1.55rem!important} h3{font-size:1.15rem!important}
[data-testid="stVerticalBlockBorderWrapper"]>div{background:white;border-radius:16px}
[data-testid="stTextArea"] textarea{background:#fbfcfe;font-size:1rem;line-height:1.6;border-radius:10px}
.stButton>button[kind="primary"]{background:var(--teal);border:0;font-weight:650;min-height:46px}
.stButton>button{border-radius:9px;min-height:42px}
[data-testid="stFileUploaderDropzone"]{border:1.5px dashed #bdc9d7;background:#f8fafc;border-radius:12px}
.brand{display:flex;align-items:center;gap:12px;margin:10px 0 28px}.brand-mark{color:var(--teal);font-size:30px;border:2px solid #009b8d;border-radius:13px;padding:0 10px}.brand-title{font-size:23px;font-weight:850;line-height:1.07;letter-spacing:-.04em}.brand-sub{font-size:13px;color:#63718b;margin-top:6px}
.eyebrow{font-size:11px;letter-spacing:.15em;font-weight:750;color:#008d80;margin-bottom:10px}
.subtitle{color:#64748b;font-size:1.05rem;margin:0 0 26px}.intro-tag{background:#e1f4ef;color:#177565;padding:7px 12px;border-radius:99px;font-size:12px;font-weight:650;display:inline-block;margin-bottom:12px}
.guide{border-top:1px solid #cfd8e5;margin-top:30px;padding-top:22px;color:#526079;font-size:14px;line-height:1.9}.guide b{color:#15213d}
.result-cards{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:14px 0}.result-card{background:#f7f9fc;border:1px solid #e1e7ef;border-radius:12px;padding:18px}.card-title{font-size:13px;font-weight:650;color:#58657e;margin-bottom:10px}.big-score{font-size:34px;line-height:1.1;font-weight:800;color:#14213c}
.badge{display:inline-block;border-radius:7px;padding:5px 11px;font-size:13px;font-weight:700}.positive{background:#e2f3e8;color:#257048}.negative{background:#ffebe5;color:#a83421}.neutral{background:#e8effc;color:#385c97}.mixed{background:#fff2d8;color:#946719}.absent{color:#718096;font-size:13px}.large{font-size:22px;padding:7px 12px}
.aspect-table{width:100%;border-collapse:separate;border-spacing:0;border:1px solid #e1e7ef;border-radius:10px;overflow:hidden;margin-top:12px;font-size:14px}.aspect-table th{text-align:left;background:#f0f4f8;color:#33415e;font-size:12px;padding:12px 16px}.aspect-table td{padding:10px 16px;border-top:1px solid #edf0f5}.aspect-table td:last-child{width:42%}
.empty-state{display:flex;align-items:center;justify-content:center;flex-direction:column;min-height:440px;text-align:center;color:#68768d;background:linear-gradient(150deg,#f9fbfd,#f0f7f5);border:1px dashed #d5e1e5;border-radius:12px;padding:32px;margin-top:14px}.empty-symbol{font-size:36px;color:#54a89f;margin-bottom:15px}.empty-state b{color:#243650;font-size:19px}.empty-state p{font-size:14px;max-width:290px;line-height:1.7}.footer{border-top:1px solid #dde4ec;margin-top:26px;padding-top:15px;font-size:12px;color:#7a879b}
@media(max-width:700px){h1{font-size:2rem!important}.block-container{padding-top:6rem}.result-card{padding:12px}.aspect-table td{padding:10px}.big-score{font-size:28px}}
</style>''', unsafe_allow_html=True)


def clear_result():
    st.session_state.pop('analysis', None)
    st.session_state.pop('analysis_error', None)


def reset_input():
    clear_result()
    st.session_state['review'] = ''
    st.session_state['upload_version'] = st.session_state.get('upload_version', 0) + 1


@st.cache_resource(show_spinner=False, max_entries=1)
def load_predictor(path, manifest_stamp):
    return Predictor(path)


def read_upload(upload):
    if upload.size > 10 * 1024 * 1024:
        raise ValueError('Ukuran foto maksimal 10 MB.')
    with Image.open(io.BytesIO(upload.getvalue())) as original:
        if original.format not in {'JPEG', 'PNG', 'WEBP'}:
            raise ValueError('Gunakan foto JPG, PNG, atau WEBP.')
        if original.width * original.height > 20_000_000:
            raise ValueError('Resolusi foto maksimal 20 megapiksel. Perkecil foto sebelum mengunggah.')
        original.load()
        return original.convert('RGB')


def result_csv(result, image_name):
    buffer = io.StringIO(newline='')
    writer = csv.writer(buffer)
    writer.writerow(['Ulasan','Foto','Jenis','Aspek','Sentimen','Skor_model','Model','Skenario'])
    # Hindari pembacaan teks pengguna sebagai formula ketika CSV dibuka di spreadsheet.
    def safe(value):
        text = str(value or '')
        return "'" + text if text.lstrip().startswith(('=', '+', '-', '@')) else text
    overall = result['overall']
    if overall:
        writer.writerow([safe(result['text']),safe(image_name),'Keseluruhan','',overall['sentiment'],
                         overall['score'],result['model'],result['scenario']])
    for row in result['aspects']:
        writer.writerow([safe(result['text']),safe(image_name),'Aspek',row['Aspek'],row['Sentimen'],
                         '' if row['Skor'] is None else row['Skor'],'IndoBERTweet ABSA',''])
    return buffer.getvalue().encode('utf-8-sig')


with st.sidebar:
    st.markdown('<div class="brand"><div class="brand-mark">···</div><div><div class="brand-title">ULASAN<br>FASHION</div><div class="brand-sub">Analisis sentimen pelanggan</div></div></div>', unsafe_allow_html=True)
    page = st.radio('Navigasi', ['Analisis Ulasan', 'Analisis Dataset', 'Tentang Aplikasi'], label_visibility='collapsed')
    st.markdown('<div class="guide"><b>Cara menggunakan</b><br>1. Masukkan teks ulasan<br>2. Unggah foto produk<br>3. Klik Analisis Ulasan<br>4. Unduh hasil jika diperlukan</div>', unsafe_allow_html=True)
    st.caption('Untuk banyak review, pilih Analisis Dataset lalu unggah CSV/XLSX dan ZIP gambar.')
    st.caption('Foto dan ulasan digunakan untuk analisis sesi ini. Aplikasi tidak menyimpannya ke dataset.')

if page == 'Tentang Aplikasi':
    st.markdown('<div class="eyebrow">TENTANG APLIKASI</div>', unsafe_allow_html=True)
    st.title('Memahami ulasan, lebih terperinci.')
    st.write('Ulasan Fashion membantu membaca sentimen keseluruhan ulasan dan sentimen pada aspek produk yang disebutkan.')
    with st.container(border=True):
        st.subheader('Dua jenis hasil')
        st.markdown('**Sentimen keseluruhan** menggabungkan teks dan foto menggunakan IndoBERTweet + Swin V2-Tiny + MCB. **Sentimen per aspek** memakai teks, deteksi aspek berbasis kamus, dan classifier IndoBERTweet.')
        st.markdown('Aspek mencakup kualitas produk, ukuran, warna & tampilan, kesesuaian barang, pengiriman, kemasan, harga, serta layanan penjual.')
    with st.container(border=True):
        st.subheader('Cara membaca hasil')
        st.write('Skor adalah probabilitas yang diberikan model, bukan jaminan ketepatan. Sentimen keseluruhan dapat berbeda dari sentimen suatu aspek. “Tidak terdeteksi” berarti kamus belum menemukan aspek tersebut; bukan kepastian bahwa aspek tidak dibahas.')
        st.caption('Prototipe penelitian. Interpretasikan hasil bersama teks dan foto asli; anotasi ABSA memerlukan validasi manusia untuk penilaian akurasi yang independen.')
    st.stop()

st.markdown('<div class="eyebrow">TEKS · GAMBAR · ASPEK PRODUK</div>', unsafe_allow_html=True)
st.title('Analisis Sentimen Ulasan')
st.markdown('<div class="subtitle">Pahami penilaian pelanggan dari teks, gambar, dan aspek produk.</div>', unsafe_allow_html=True)
@st.cache_resource(show_spinner='Menyiapkan model tersimpan…', max_entries=1)
def prepare_bundle(config_text, bundle_override):
    import json
    return Path(bundle_override) if bundle_override else ensure_bundle(Path(__file__).parent, json.loads(config_text))

path = Path(__file__).parent / 'artifacts'
try:
    path = prepare_bundle((Path(__file__).parent/'deployment.json').read_text(encoding='utf-8'), os.environ.get('FASHION_BUNDLE_DIR', ''))
    manifest, missing = bundle_status(path)
except (OSError, ValueError, KeyError, TimeoutError) as exc:
    logging.getLogger(__name__).error('Konfigurasi bundle tidak valid: %s', exc)
    manifest, missing = None, ['konfigurasi bundle']
ready = manifest is not None and not missing
absa_only = bool(manifest and manifest.get('mode') == 'absa_only')
if not ready:
    st.info('Model belum tersedia pada aplikasi ini. Tampilan dapat dibuka; analisis aktif setelah pengelola memasang model tersimpan.')
elif absa_only:
    st.info('Analisis per aspek tersedia. Sentimen keseluruhan belum tersedia karena model multimodal belum dipasang.')

if page == 'Analisis Dataset':
    render_batch(path, ready, absa_only, load_predictor)
    st.stop()

left, right = st.columns([.92, 1.28], gap='large')
with left, st.container(border=True):
    st.subheader('Masukkan Ulasan')
    text = st.text_area('Teks ulasan', height=180, max_chars=6000, key='review', on_change=clear_result,
                        placeholder='Contoh: Bahannya lembut dan nyaman, tetapi ukurannya kekecilan. Pengirimannya juga lama.')
    uploaded = st.file_uploader('Foto produk', type=['jpg','jpeg','png','webp'],
                                key=f'photo_{st.session_state.get("upload_version", 0)}', on_change=clear_result)
    photo, photo_error = None, None
    if uploaded is not None:
        try:
            photo = read_upload(uploaded)
            thumb = photo.copy()
            thumb.thumbnail((460, 220))
            st.image(thumb, caption=uploaded.name)
        except (ValueError, OSError, UnidentifiedImageError, Image.DecompressionBombError):
            photo_error = 'Foto tidak dapat dibaca. Gunakan JPG, PNG, atau WEBP, maksimal 10 MB dan 20 megapiksel.'
            st.error(photo_error)
    clicked = st.button('Analisis Ulasan', type='primary', use_container_width=True, disabled=not ready)
    st.button('Reset', use_container_width=True, on_click=reset_input)
    st.caption('Satu ulasan dan satu foto untuk setiap analisis.')
    if clicked:
        clear_result()
        if not text.strip():
            st.error('Masukkan teks ulasan terlebih dahulu.')
        elif photo_error:
            st.error('Perbaiki unggahan foto sebelum melanjutkan.')
        elif photo is None and not absa_only:
            st.error('Unggah foto produk untuk analisis teks dan gambar.')
        else:
            try:
                with st.spinner('Menganalisis ulasan…'):
                    predictor = load_predictor(str(path.resolve()), (path/'manifest.json').stat().st_mtime_ns)
                    answer = predictor.predict(text, photo)
                    answer['image_name'] = uploaded.name if uploaded else ''
                    st.session_state['analysis'] = answer
            except ValueError as exc:
                st.error(str(exc))
            except Exception:
                logging.getLogger(__name__).exception('Model tidak berhasil dimuat atau dijalankan')
                st.error('Analisis belum berhasil. Model mungkin belum terpasang lengkap; hubungi pengelola aplikasi.')

with right, st.container(border=True):
    st.subheader('Hasil Analisis')
    result = st.session_state.get('analysis')
    if result is None:
        st.markdown('<div class="empty-state"><div class="empty-symbol">◎</div><b>Ulasanmu, dalam perspektif baru.</b><p>Masukkan ulasan dan foto produk. Hasil sentimen keseluruhan dan delapan aspek akan muncul di sini.</p></div>', unsafe_allow_html=True)
    else:
        overall = result['overall']
        if overall:
            css = 'positive' if overall['sentiment'] == 'Positif' else 'negative'
            st.markdown(f'<div class="result-cards"><div class="result-card"><div class="card-title">Sentimen keseluruhan</div><span class="badge large {css}">{overall["sentiment"]}</span></div><div class="result-card"><div class="card-title">Skor model</div><div class="big-score">{overall["score"]:.1%}</div></div></div>', unsafe_allow_html=True)
            st.caption('Analisis keseluruhan menggunakan teks dan gambar. Skor model bukan jaminan ketepatan prediksi.')
        else:
            st.caption('Sentimen keseluruhan belum tersedia. Hasil di bawah hanya berdasarkan teks ulasan.')
        st.divider()
        st.subheader('Sentimen per Aspek')
        st.caption('ABSA berdasarkan teks ulasan')
        colors = {'Positif':'positive','Negatif':'negative','Netral':'neutral','Campuran':'mixed'}
        rows = []
        for row in result['aspects']:
            sentiment = html.escape(row['Sentimen'])
            label = f'<span class="badge {colors[row["Sentimen"]]}">{sentiment}</span>' if row['Sentimen'] in colors else f'<span class="absent">{sentiment}</span>'
            rows.append(f'<tr><td>{html.escape(row["Aspek"])}</td><td>{label}</td></tr>')
        st.markdown('<table class="aspect-table"><thead><tr><th>ASPEK</th><th>SENTIMEN</th></tr></thead><tbody>'+''.join(rows)+'</tbody></table>', unsafe_allow_html=True)
        st.caption('Aspek yang tidak terdeteksi belum tentu tidak dibahas.')
        st.download_button('Unduh Hasil CSV', data=result_csv(result,result['image_name']), file_name='hasil_analisis_ulasan.csv', mime='text/csv', use_container_width=True)

st.markdown('<div class="footer">Ulasan Fashion · Prototipe analisis sentimen multimodal dan aspek produk</div>', unsafe_allow_html=True)
