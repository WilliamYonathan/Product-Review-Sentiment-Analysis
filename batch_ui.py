"""Dataset mode for the existing Streamlit app."""
import csv
import logging
import tempfile
import zipfile
from pathlib import Path

import streamlit as st

from batch_analysis import ImageArchive, preview_table, run_batch, sheet_names
from batch_results import render_batch_details


def clear_batch_results():
    st.session_state.pop('batch_report', None)
    st.session_state.pop('batch_details_index', None)
    st.session_state.pop('batch_detail_status', None)
    directory = st.session_state.pop('batch_directory', None)
    if directory is not None:
        directory.cleanup()


def reset_batch():
    clear_batch_results()
    st.session_state.pop('batch_preview', None)
    st.session_state.pop('batch_sheets', None)
    st.session_state['batch_version'] = st.session_state.get('batch_version', 0) + 1


def preferred_column(headers, candidates, optional=False):
    folded = {h.lower().replace(' ', '_'): h for h in headers}
    for candidate in candidates:
        if candidate in folded:
            return headers.index(folded[candidate]) + int(optional)
    return 0


def render_batch(path, ready, absa_only, load_predictor):
    st.subheader('Analisis Dataset')
    st.write('Unggah banyak ulasan dalam CSV/XLSX dan kumpulan gambar dalam ZIP. Satu gambar digunakan untuk setiap review.')
    with st.expander('Format dataset dan pencocokan gambar', expanded=False):
        st.markdown('''- Baris pertama berisi nama kolom; kolom teks wajib diisi.
- Pilih kolom nama gambar, misalnya `Image_Name` atau `Image_Path`. Isinya dapat berupa `foto1.jpg` atau `folder/foto1.jpg` sesuai ZIP. Nama file peka huruf besar/kecil.
- Jika tidak ada kolom gambar, pilih kolom `Review_ID`. Pencocokan otomatis mendukung `123.jpg` atau `123_1.jpg`, `123_2.jpg`. Gambar pertama menurut urutan nama digunakan. Pola `WPS_1769826835_image_2.jpeg` juga didukung: pilih kolom `Product_Code`. Angka gambar boleh 1, 2, atau lainnya; gambar dengan nomor terkecil yang tersedia digunakan.
- Jika nama file sama di beberapa folder, tulis path relatif lengkap agar gambar tidak tertukar.
- Simpan ID sebagai teks di Excel untuk mempertahankan angka nol di depan. Kolom tambahan dipertahankan dalam hasil dengan awalan `Input_`.
- XLSX: pilih satu sheet; gunakan nilai biasa, bukan formula. CSV: UTF-8, koma/titik koma/tab/pipe.
- Maksimal per sesi: 50.000 review atau laporan 64 MB. Jika batas tercapai, hasil ditandai belum lengkap dan dapat diunduh.''')
        st.download_button('Unduh Template CSV',
            data=('Review_ID,Review_Text,Image_Name\n'
                  '0001,"Bahannya lembut dan ukurannya pas.",gambar/0001_1.jpg\n'
                  '0002,"Jahitannya kurang rapi dan ukurannya kekecilan.",gambar/0002_1.jpg\n').encode('utf-8-sig'),
            file_name='template_review_batch.csv', mime='text/csv', key='batch_template')
    st.caption('Batas upload: 1.024 MB (1 GiB) per file. Gambar individual: maksimal 10 MB dan 20 megapiksel. '
               'Streamlit menyimpan unggahan di RAM; file mendekati 1 GB dapat melampaui kapasitas server. '
               'Mulai dengan ZIP kecil dan pecah arsip bila diperlukan.')
    version = st.session_state.get('batch_version', 0)
    col_data, col_images = st.columns(2)
    with col_data:
        dataset = st.file_uploader('Dataset ulasan (CSV / XLSX)', type=['csv', 'xlsx'],
                                   key=f'batch_data_{version}', on_change=clear_batch_results)
    with col_images:
        images = st.file_uploader('ZIP gambar', type=['zip'], key=f'batch_images_{version}',
                                 on_change=clear_batch_results, disabled=absa_only)
        if absa_only:
            st.caption('Bundle saat ini hanya ABSA: seluruh review dianalisis berdasarkan teks.')
    st.button('Reset Dataset', on_click=reset_batch)
    if dataset is None:
        st.info('Unggah dataset untuk memilih kolom dan melihat pratinjau.')
        return
    identity = getattr(dataset, 'file_id', (dataset.name, dataset.size))
    options = {}
    try:
        if dataset.name.lower().endswith('.xlsx'):
            cached = st.session_state.get('batch_sheets')
            if cached is None or cached[0] != identity:
                cached = (identity, sheet_names(dataset))
                st.session_state['batch_sheets'] = cached
            options['sheet'] = st.selectbox('Sheet dataset', cached[1], on_change=clear_batch_results)
        else:
            with st.expander('Pengaturan CSV', expanded=False):
                a, b = st.columns(2)
                options['encoding'] = a.selectbox('Encoding', ['utf-8-sig', 'cp1252', 'latin-1'],
                                                   on_change=clear_batch_results)
                options['separator'] = b.selectbox('Pemisah kolom', ['Otomatis', ',', ';', '\t', '|'],
                                                    format_func=lambda value: 'Tab' if value == '\t' else value,
                                                    on_change=clear_batch_results)
        signature = (identity, tuple(options.items()))
        cached = st.session_state.get('batch_preview')
        if cached is None or cached[0] != signature:
            headers, preview = preview_table(dataset, **options)
            cached = (signature, headers, preview)
            st.session_state['batch_preview'] = cached
        _, headers, preview = cached
    except Exception as exc:
        clear_batch_results()
        logging.getLogger(__name__).exception('Dataset tidak dapat dibaca')
        st.error(f'Dataset tidak dapat dibaca: {exc}. Periksa format file, header, sheet, atau pengaturan CSV.')
        return
    a, b, c = st.columns(3)
    text_column = a.selectbox('Kolom teks ulasan', headers,
        index=preferred_column(headers, ['review_text', 'review_text_normalize', 'ulasan', 'review', 'text', 'teks']),
        on_change=clear_batch_results)
    optional = [None] + headers
    id_column = b.selectbox('Kolom ID review', optional,
        index=preferred_column(headers, ['review_id', 'id', 'id_review'], optional=True),
        format_func=lambda v: 'Tidak dipilih' if v is None else v, on_change=clear_batch_results)
    image_column = c.selectbox('Kolom nama / path gambar', optional,
        index=preferred_column(headers, ['image_name', 'image_file', 'image_path', 'nama_gambar', 'gambar', 'foto'], optional=True),
        format_func=lambda v: 'Otomatis dari ID review' if v is None else v,
        on_change=clear_batch_results, disabled=absa_only)
    product_column = st.selectbox('Kolom kode produk (untuk nama gambar)', optional,
        index=preferred_column(headers, ['product_code', 'kode_produk'], optional=True),
        format_func=lambda value: 'Tidak dipilih' if value is None else value,
        on_change=clear_batch_results, disabled=absa_only)
    if image_column is None and not absa_only:
        st.caption('Pencocokan otomatis: Product_Code + Review_ID, misalnya WPS_1769826835_image_2.jpeg. '
                   'Kolom Review_Image_URL boleh tetap ada dan tidak dipakai.')
    url_selected = bool(image_column and any(
        str(row.get(image_column, '')).strip().lower().startswith(('http://', 'https://')) for row in preview))
    if url_selected and not absa_only:
        st.error('Kolom yang dipilih berisi URL. Pilih Otomatis dari ID review pada kolom nama/path gambar, '
                 'Review_ID pada kolom ID, dan Product_Code pada kolom kode produk.')
    st.caption('Pratinjau maksimal 10 baris pertama. Semua baris dalam batas sesi diproses saat analisis dijalankan.')
    if preview:
        st.dataframe(preview, use_container_width=True)
    else:
        st.warning('Dataset hanya berisi header; tambahkan baris review.')
    if not absa_only and image_column is None and id_column is None:
        st.warning('Pilih kolom nama gambar atau ID review untuk memasangkan teks dengan foto.')
    if st.button('Analisis Semua Review', type='primary', disabled=not ready or not preview or (url_selected and not absa_only)):
        clear_batch_results()
        if not absa_only and images is None:
            st.error('Unggah ZIP gambar terlebih dahulu.')
        elif not absa_only and image_column is None and id_column is None:
            st.error('Pilih kolom nama gambar atau ID review terlebih dahulu.')
        else:
            archive = None
            directory = tempfile.TemporaryDirectory(prefix='fashion_batch_')
            status = st.empty()
            try:
                with st.spinner('Memproses review satu per satu. Tunggu hingga selesai sebelum mengubah input…'):
                    if not absa_only:
                        archive = ImageArchive(images)
                    predictor = load_predictor(str(path.resolve()), (path / 'manifest.json').stat().st_mtime_ns)
                    report_path = Path(directory.name) / 'hasil_analisis_dataset.csv'
                    def progress(summary):
                        status.info(f'{summary.processed:,} review diproses · {summary.succeeded:,} berhasil · {summary.failed:,} gagal')
                    summary = run_batch(dataset, report_path, predictor, text_column=text_column,
                        id_column=id_column, image_column=image_column, product_column=product_column, archive=archive,
                        absa_only=absa_only, options=options, on_progress=progress)
                    st.session_state['batch_report'] = summary
                    st.session_state['batch_directory'] = directory
            except (ValueError, OSError, UnicodeError, csv.Error, zipfile.BadZipFile) as exc:
                st.error(f'Analisis belum dapat dijalankan: {exc}')
            except Exception:
                logging.getLogger(__name__).exception('Analisis dataset gagal')
                st.error('Analisis dataset gagal. Periksa log aplikasi; coba file lebih kecil jika memori tidak cukup.')
            finally:
                if archive is not None:
                    archive.close()
                if 'batch_directory' not in st.session_state:
                    directory.cleanup()
                status.empty()
    summary = st.session_state.get('batch_report')
    if summary is not None:
        st.subheader('Hasil Analisis Dataset')
        a, b, c = st.columns(3)
        a.metric('Review diproses', summary.processed)
        b.metric('Berhasil', summary.succeeded)
        c.metric('Gagal', summary.failed)
        if not summary.complete:
            st.warning(summary.message)
        elif summary.failed:
            st.warning('Pemrosesan selesai dengan baris gagal. Lihat kolom Status dan Pesan untuk memperbaiki inputnya.')
        elif summary.processed:
            st.success('Seluruh review berhasil diproses.')
        else:
            st.info('Tidak ada baris review untuk diproses.')
        if summary.sentiments:
            positive, negative = st.columns(2)
            total = sum(summary.sentiments.values())
            for column, sentiment in ((positive, 'Positif'), (negative, 'Negatif')):
                count = summary.sentiments.get(sentiment, 0)
                column.metric(f'Sentimen {sentiment.lower()}', f'{count:,} review')
                column.caption(f'{count / total:.1%} dari {total:,} review dengan prediksi keseluruhan.')
        report_path = Path(st.session_state['batch_directory'].name) / 'hasil_analisis_dataset.csv'
        render_batch_details(report_path, images, summary.sentiments)
        with st.expander('Tabel hasil dan status (pratinjau 200 baris)'):
            if summary.preview:
                leading = ['Baris_Dataset', 'Review_ID', 'Status', 'Sentimen_Keseluruhan', 'Skor_Model', 'Pesan']
                ordered = [{**{key: row.get(key, '') for key in leading},
                            **{key: value for key, value in row.items() if key not in leading}}
                           for row in summary.preview]
                st.dataframe(ordered, use_container_width=True)
                st.caption('Unduh CSV untuk seluruh hasil yang diproses, termasuk semua aspek dan kolom input.')
        with report_path.open('rb') as report:
            st.download_button('Unduh Hasil Dataset CSV', report, file_name=report_path.name,
                               mime='text/csv', key='batch_download')
