"""Shared prediction display for single-review and dataset results."""
import html
import streamlit as st


def render_prediction_result(result):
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
