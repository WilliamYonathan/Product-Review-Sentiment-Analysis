"""Browse completed batch predictions without running models again."""
import csv
import math
from collections import Counter

import streamlit as st

from batch_analysis import ImageArchive
from preprocessing import ASPECTS
from result_view import render_prediction_result


def report_index(path):
    entries = []
    aspects = {aspect: Counter() for aspect in ASPECTS}
    with path.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            entries.append((int(row['Baris_Dataset']), row.get('Review_ID', ''), row['Status']))
            if row['Status'] == 'Berhasil':
                for aspect in ASPECTS:
                    sentiment = row.get(f'{aspect}_Sentimen') or 'Tidak terdeteksi'
                    aspects[aspect][sentiment] += 1
    return entries, aspects


def report_row(path, number):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            if int(row['Baris_Dataset']) == number:
                return row
    raise ValueError('Review tidak ditemukan di laporan sesi ini.')


def row_prediction(row):
    if row['Status'] != 'Berhasil':
        raise ValueError('Review gagal tidak memiliki hasil prediksi.')
    overall = None
    if row.get('Skor_Model', '') != '':
        score = float(row['Skor_Model'])
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError('Skor hasil tidak valid.')
        overall = {'sentiment': row['Sentimen_Keseluruhan'], 'score': score}
    aspects = []
    for aspect in ASPECTS:
        value = row.get(f'{aspect}_Skor', '')
        aspects.append({'Aspek': aspect, 'Sentimen': row.get(f'{aspect}_Sentimen') or 'Tidak terdeteksi',
                        'Skor': float(value) if value else None})
    return {'text': row['Review_Text'], 'overall': overall, 'aspects': aspects,
            'model': row.get('Model', ''), 'scenario': row.get('Skenario', '')}


# Use the same colors for sentiment in both charts; absence remains a separate category.
SENTIMENT_COLORS = {
    'Positif': '#008D80', 'Negatif': '#D9534F', 'Netral': '#4C78A8',
    'Campuran': '#E6A532', 'Tidak terdeteksi': '#B8C2CC',
}


def chart_records(sentiments, aspects):
    overall_total = sum(sentiments.get(label, 0) for label in ('Positif', 'Negatif'))
    pie = [{'Sentimen': label, 'Jumlah': sentiments.get(label, 0),
            'Persentase': sentiments.get(label, 0) / overall_total}
           for label in ('Positif', 'Negatif') if overall_total and sentiments.get(label, 0) > 0]
    bars = []
    for aspect in ASPECTS:
        counts = aspects.get(aspect, {})
        total = sum(counts.get(label, 0) for label in SENTIMENT_COLORS)
        for order, label in enumerate(SENTIMENT_COLORS):
            count = counts.get(label, 0)
            bars.append({'Aspek': aspect, 'Sentimen': label, 'Jumlah': count,
                         'Persentase': count / total if total else 0, 'Urutan': order})
    return pie, bars


def pie_chart_spec():
    return {
        '$schema': 'https://vega.github.io/schema/vega-lite/v5.json',
        'height': 340,
        'encoding': {
            'theta': {'field': 'Jumlah', 'type': 'quantitative', 'stack': True},
            'color': {'field': 'Sentimen', 'type': 'nominal',
                      'scale': {'domain': ['Positif', 'Negatif'],
                                'range': [SENTIMENT_COLORS['Positif'], SENTIMENT_COLORS['Negatif']]},
                      'legend': {'title': None, 'orient': 'bottom'}},
            'order': {'field': 'Sentimen', 'type': 'nominal'},
            'tooltip': [{'field': 'Sentimen', 'type': 'nominal'},
                        {'field': 'Jumlah', 'type': 'quantitative', 'format': ',.0f', 'title': 'Jumlah review'},
                        {'field': 'Persentase', 'type': 'quantitative', 'format': '.1%', 'title': 'Persentase'}],
        },
        'layer': [
            {'mark': {'type': 'arc', 'innerRadius': 0, 'outerRadius': 125, 'stroke': 'white', 'strokeWidth': 2}},
            {'mark': {'type': 'text', 'radius': 78, 'fontSize': 14, 'fontWeight': 'bold'},
             'encoding': {'text': {'condition': {'test': 'datum.Persentase >= 0.06', 'field': 'Persentase',
                                                        'type': 'quantitative', 'format': '.1%'}, 'value': ''},
                          'color': {'value': 'white'}}},
        ],
        'view': {'stroke': None},
    }


def aspect_chart_spec():
    return {
        '$schema': 'https://vega.github.io/schema/vega-lite/v5.json',
        'height': 340,
        'mark': {'type': 'bar'},
        'encoding': {
            'y': {'field': 'Aspek', 'type': 'nominal', 'sort': ASPECTS,
                  'axis': {'title': None, 'labelLimit': 190}},
            'x': {'field': 'Jumlah', 'type': 'quantitative', 'stack': 'zero',
                  'title': 'Jumlah review', 'scale': {'zero': True},
                  'axis': {'tickMinStep': 1, 'format': ',.0f'}},
            'color': {'field': 'Sentimen', 'type': 'nominal',
                      'scale': {'domain': list(SENTIMENT_COLORS), 'range': list(SENTIMENT_COLORS.values())},
                      'legend': {'title': None, 'orient': 'bottom', 'columns': 3, 'labelLimit': 180}},
            'order': {'field': 'Urutan', 'type': 'quantitative'},
            'tooltip': [{'field': 'Aspek', 'type': 'nominal'}, {'field': 'Sentimen', 'type': 'nominal'},
                        {'field': 'Jumlah', 'type': 'quantitative', 'format': ',.0f', 'title': 'Jumlah review'},
                        {'field': 'Persentase', 'type': 'quantitative', 'format': '.1%', 'title': 'Persentase pada aspek'}],
        },
        'view': {'stroke': None},
    }


def render_sentiment_charts(sentiments, aspects):
    pie, bars = chart_records(sentiments, aspects)
    overall_col, aspect_col = st.columns([1, 1.7], gap='large')
    with overall_col:
        st.subheader('Distribusi Sentimen Keseluruhan')
        if pie:
            st.vega_lite_chart(pie, pie_chart_spec(), use_container_width=True, key='batch_overall_pie')
            st.caption('Persentase dari seluruh review dengan prediksi keseluruhan yang berhasil. '
                       'Arahkan kursor ke irisan untuk melihat jumlah dan persentase.')
        else:
            st.info('Belum ada prediksi sentimen keseluruhan yang berhasil untuk ditampilkan pada pie chart.')
    with aspect_col:
        st.subheader('Sentimen Tiap Aspek')
        if any(row['Jumlah'] for row in bars):
            st.vega_lite_chart(bars, aspect_chart_spec(), use_container_width=True, key='batch_aspect_bars')
            st.caption('Bar chart bertumpuk dari seluruh review berhasil. Abu-abu berarti aspek tidak terdeteksi, '
                       'bukan sentimen netral. Arahkan kursor ke batang untuk melihat rinciannya.')
        else:
            st.info('Belum ada hasil aspek yang berhasil untuk ditampilkan pada bar chart.')


def render_batch_details(path, images, sentiments=None):
    signature = (str(path), path.stat().st_size, path.stat().st_mtime_ns)
    cached = st.session_state.get('batch_details_index')
    if cached is None or cached[0] != signature:
        entries, aspects = report_index(path)
        cached = (signature, entries, aspects)
        st.session_state['batch_details_index'] = cached
    _, entries, aspects = cached
    if not entries:
        return
    render_sentiment_charts(sentiments or {}, aspects)
    with st.expander('Ringkasan sentimen per aspek seluruh review berhasil'):
        labels = ['Positif', 'Negatif', 'Netral', 'Campuran', 'Tidak terdeteksi']
        st.dataframe([{'Aspek': aspect, **{label: count[label] for label in labels}}
                      for aspect, count in aspects.items()], use_container_width=True, hide_index=True)
        st.caption('Jumlah review per sentimen aspek, dihitung dari seluruh hasil berhasil yang sudah diproses. '
                   'Review gagal tidak dihitung; Tidak terdeteksi bukan berarti Netral.')
    with st.expander('Lihat detail analisis per review', expanded=False):
        st.subheader('Detail Analisis per Review')
        st.caption('Pilih review untuk melihat teks, foto, sentimen keseluruhan, dan hasil per aspek. '
                   'Semua hasil yang diproses dapat dipilih, termasuk di luar 200 baris pratinjau. '
                   'Mengganti pilihan tidak menjalankan model ulang.')
        status = st.selectbox('Filter status hasil', ['Berhasil', 'Semua', 'Gagal'], key='batch_detail_status')
        choices = [item for item in entries if status == 'Semua' or item[2] == status]
        if not choices:
            st.info('Tidak ada review dengan status ini. Pilih status lain untuk melihat hasil.')
            return
        lookup = {number: (review_id, state) for number, review_id, state in choices}
        def label(number):
            review_id, state = lookup[number]
            return f'Baris {number} · ID {review_id or "—"} · {state}'
        selected = st.selectbox('Pilih review (ketik ID atau nomor baris)', list(lookup), format_func=label,
                                key=f'batch_detail_review_{path.parent.name}_{status}')
        row = report_row(path, selected)
        left, right = st.columns([.92, 1.28], gap='large')
        with left, st.container(border=True):
            st.subheader('Ulasan Terpilih')
            st.caption(f'Baris dataset {selected} · Review ID: {row.get("Review_ID") or "—"}')
            st.text(row.get('Review_Text', ''))
            filename = row.get('Image_File', '')
            if row['Status'] == 'Berhasil' and filename and images is not None:
                archive = None
                photo = None
                try:
                    archive = ImageArchive(images)
                    info, _ = archive.resolve(filename=filename)
                    photo = archive.read(info)
                    photo.thumbnail((600, 360))
                    st.image(photo, caption=filename)
                except Exception:
                    st.warning('Foto pratinjau tidak dapat dibaca dari ZIP. Hasil prediksi tersimpan tetap ditampilkan.')
                finally:
                    if photo is not None:
                        photo.close()
                    if archive is not None:
                        archive.close()
            elif row['Status'] == 'Berhasil' and filename:
                st.caption('ZIP tidak tersedia untuk pratinjau foto.')
        with right, st.container(border=True):
            st.subheader('Hasil Analisis')
            if row['Status'] != 'Berhasil':
                st.warning('Review ini gagal diproses; hasil sentimen tidak tersedia.')
                st.write(row.get('Pesan') or 'Lihat pesan pada CSV hasil.')
            else:
                prediction = row_prediction(row)
                render_prediction_result(prediction)
                if row.get('Pesan'):
                    st.caption(row['Pesan'])
                st.caption(f'Model: {row.get("Model", "")} · Skenario: {row.get("Skenario") or "—"}')
