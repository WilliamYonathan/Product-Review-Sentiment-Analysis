"""Streaming dataset input and per-review inference; existing models stay unchanged."""
import csv
import io
import logging
import re
import stat
import warnings
import zipfile
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import PurePosixPath

from PIL import Image

MAX_UPLOAD_BYTES = 1024 * 1024 * 1024
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 20_000_000
MAX_ROWS = 50_000
MAX_REPORT_BYTES = 64 * 1024 * 1024
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp'}
# The CSV reader's default 128 KiB limit is too small for some exported fields.
csv.field_size_limit(8 * 1024 * 1024)


def check_upload(upload):
    if upload is None:
        raise ValueError('Unggah file terlebih dahulu.')
    pos = upload.tell()
    upload.seek(0, 2)
    size = upload.tell()
    upload.seek(pos)
    if size > MAX_UPLOAD_BYTES:
        raise ValueError('Ukuran maksimal setiap file adalah 1.024 MB (1 GiB).')


@contextmanager
def text_stream(upload, encoding):
    upload.seek(0)
    stream = io.TextIOWrapper(upload, encoding=encoding, newline='')
    try:
        yield stream
    finally:
        stream.detach()  # Streamlit owns the upload; never close it here.
        upload.seek(0)


def validate_headers(values):
    headers = [str(v).strip() if v is not None else '' for v in values]
    if not headers or not any(headers):
        raise ValueError('Baris pertama harus berisi nama kolom.')
    if any(not h for h in headers) or len(set(headers)) != len(headers):
        raise ValueError('Nama kolom harus unik dan tidak boleh kosong.')
    return headers


def _check_xlsx(upload):
    upload.seek(0)
    with zipfile.ZipFile(upload) as archive:
        if sum(x.file_size for x in archive.infolist()) > 2 * 1024**3:
            raise ValueError('Isi XLSX terlalu besar setelah dekompresi. Gunakan CSV atau pecah dataset.')
    upload.seek(0)


def sheet_names(upload):
    from openpyxl import load_workbook
    check_upload(upload)
    _check_xlsx(upload)
    workbook = load_workbook(upload, read_only=True, data_only=True)
    try:
        return workbook.sheetnames
    finally:
        workbook.close()
        upload.seek(0)


def table_rows(upload, *, sheet=None, encoding='utf-8-sig', separator='Otomatis'):
    """Yield (spreadsheet row number, values); row 1 is the validated header."""
    check_upload(upload)
    if upload.name.lower().endswith('.csv'):
        with text_stream(upload, encoding) as stream:
            sample = stream.read(65536)
            stream.seek(0)
            delimiter = separator
            if separator == 'Otomatis':
                try:
                    delimiter = csv.Sniffer().sniff(sample, delimiters=',;\t|').delimiter
                except csv.Error:
                    delimiter = ','
            rows = csv.reader(stream, delimiter=delimiter)
            for number, values in enumerate(rows, 1):
                yield number, values
    elif upload.name.lower().endswith('.xlsx'):
        from openpyxl import load_workbook
        _check_xlsx(upload)
        workbook = load_workbook(upload, read_only=True, data_only=True)
        try:
            worksheet = workbook[sheet] if sheet else workbook.worksheets[0]
            for number, values in enumerate(worksheet.iter_rows(values_only=True), 1):
                yield number, ['' if v is None else str(int(v)) if isinstance(v, float) and v.is_integer() else str(v) for v in values]
        finally:
            workbook.close()
            upload.seek(0)
    else:
        raise ValueError('Dataset harus berformat CSV atau XLSX.')


def preview_table(upload, **options):
    rows = table_rows(upload, **options)
    try:
        first = next(rows, None)
        if first is None:
            raise ValueError('Dataset kosong.')
        headers = validate_headers(first[1])
        preview = []
        for _, values in rows:
            preview.append(dict(zip(headers, values)))
            if len(preview) == 10:
                break
        return headers, preview
    finally:
        rows.close()


def _path(name):
    name = str(name).strip().replace('\\', '/')
    path = PurePosixPath(name)
    if not name or path.is_absolute() or '..' in path.parts or ':' in name:
        raise ValueError('Nama gambar harus berupa nama file atau path relatif di dalam ZIP.')
    return path.as_posix()


def normalize_review_id(value):
    text = str(value).strip()
    # Integral IDs exported to CSV/Excel sometimes end in .0; retain leading zeros.
    return re.sub(r'\.0+$', '', text) if re.fullmatch(r'\d+\.0+', text) else text


class ImageArchive:
    """Index names only. Read one bounded member at a time without extracting ZIP."""
    def __init__(self, upload):
        check_upload(upload)
        upload.seek(0)
        self.zip = zipfile.ZipFile(upload)
        self.paths = defaultdict(list)
        self.basenames = defaultdict(list)
        self.stems = defaultdict(list)
        self.id_prefixes = defaultdict(list)
        self.product_images = defaultdict(list)
        self.review_products = defaultdict(set)
        try:
            members = self.zip.infolist()
            if len(members) > 100_000:
                raise ValueError('ZIP maksimal berisi 100.000 file/folder; pecah arsip menjadi beberapa bagian.')
            for info in members:
                if info.is_dir():
                    continue
                name = _path(info.filename)
                path = PurePosixPath(name)
                if '__MACOSX' in path.parts or path.name.startswith('.'):
                    continue
                if path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                if stat.S_ISLNK(info.external_attr >> 16):
                    raise ValueError('ZIP tidak boleh mengandung tautan simbolis.')
                self.paths[name].append(info)
                self.basenames[path.name].append(info)
                self.stems[path.stem].append(info)
                match = re.fullmatch(r'(.+)_(\d+)_image_(\d+)', path.stem, flags=re.IGNORECASE)
                if match:
                    code, review_id, _ = match.groups()
                    self.product_images[(code, review_id)].append(info)
                    self.review_products[review_id].add(code)
                # Retain support for the original ID_1.jpg naming convention.
                prefix, sep, index = path.stem.rpartition('_')
                if sep and index.isdigit():
                    self.id_prefixes[prefix].append(info)
            if not self.paths:
                raise ValueError('ZIP tidak berisi gambar JPG, PNG, atau WEBP.')
        except Exception:
            self.close()
            raise

    def close(self):
        self.zip.close()

    def resolve(self, filename='', review_id='', product_code=''):
        if filename:
            if str(filename).strip().lower().startswith(('http://', 'https://')):
                raise ValueError('Kolom gambar berisi URL. Pilih Otomatis dari ID review dan pilih kolom Product_Code, atau gunakan nama/path file ZIP.')
            name = _path(filename)
            matches = self.paths.get(name, [])
            if not matches and '/' not in name:
                matches = self.basenames.get(PurePosixPath(name).name, [])
            if len(matches) != 1:
                raise ValueError('Gambar tidak ditemukan atau nama ambigu di ZIP; gunakan path relatif lengkap.')
            return matches[0], ''
        review_id = normalize_review_id(review_id)
        if not review_id:
            raise ValueError('Nama gambar atau Review_ID kosong.')
        matches = self.stems.get(review_id, [])
        if not matches:
            matches = self.id_prefixes.get(review_id, [])
        product_code = str(product_code).strip()
        products = self.review_products.get(review_id, set())
        if product_code:
            product_matches = self.product_images.get((product_code, review_id), [])
            if product_matches:
                matches = product_matches
            elif products:
                raise ValueError('Tidak ada gambar untuk pasangan Product_Code dan Review_ID ini; kode produk lain tidak digunakan.')
        elif products:
            if len(products) > 1 or matches:
                raise ValueError('Review_ID cocok dengan beberapa produk/pola nama; pilih kolom Product_Code atau path gambar lengkap.')
            matches = self.product_images[(next(iter(products)), review_id)]
        if not matches:
            raise ValueError('Tidak ada gambar sesuai Product_Code/Review_ID di ZIP. Periksa kelengkapan gambar atau pilih kolom nama/path gambar.')
        if len({PurePosixPath(_path(i.filename)).parent for i in matches}) > 1:
            raise ValueError('Review_ID cocok dengan beberapa folder; pilih kolom path gambar agar tidak tertukar.')
        if len({i.filename for i in matches}) != len(matches):
            raise ValueError('ZIP memiliki nama gambar duplikat.')
        def sort_key(info):
            return [int(p) if p.isdigit() else p.lower() for p in re.split(r'(\d+)', info.filename)]
        selected = sorted(matches, key=sort_key)[0]
        note = 'Beberapa gambar cocok; digunakan gambar pertama berdasarkan urutan nama.' if len(matches) > 1 else ''
        return selected, note

    def read(self, info):
        if info.flag_bits & 1:
            raise ValueError('Gambar di ZIP dilindungi kata sandi.')
        if info.file_size > MAX_IMAGE_BYTES:
            raise ValueError('Ukuran setiap gambar maksimal 10 MB.')
        if info.compress_size and info.file_size / info.compress_size > 200:
            raise ValueError('Rasio kompresi gambar terlalu tinggi.')
        with self.zip.open(info) as member:
            data = member.read(MAX_IMAGE_BYTES + 1)
        if len(data) > MAX_IMAGE_BYTES:
            raise ValueError('Ukuran setiap gambar maksimal 10 MB.')
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as original:
                if original.format not in {'JPEG', 'PNG', 'WEBP'}:
                    raise ValueError('Isi file bukan gambar JPG, PNG, atau WEBP.')
                if original.width * original.height > MAX_PIXELS:
                    raise ValueError('Resolusi setiap gambar maksimal 20 megapiksel.')
                original.load()
                return original.convert('RGB')


def spreadsheet_safe(value):
    text = '' if value is None else str(value)
    return "'" + text if text.lstrip().startswith(('=', '+', '-', '@')) else text


@dataclass
class BatchReport:
    processed: int = 0
    succeeded: int = 0
    failed: int = 0
    complete: bool = True
    message: str = ''
    sentiments: Counter = field(default_factory=Counter)
    preview: list = field(default_factory=list)


def run_batch(upload, report_path, predictor, *, text_column, id_column=None,
              image_column=None, product_column=None, archive=None, absa_only=False, options=None,
              on_progress=None):
    """Write every processed row, including errors, to a disk-backed UTF-8 CSV."""
    from preprocessing import ASPECTS
    rows = table_rows(upload, **(options or {}))
    summary = BatchReport()
    try:
        first = next(rows, None)
        headers = validate_headers(first[1] if first else [])
        for column in (text_column, id_column, image_column, product_column):
            if column is not None and column not in headers:
                raise ValueError(f'Kolom tidak ditemukan: {column}')
        if not absa_only and archive is None:
            raise ValueError('Unggah ZIP gambar untuk analisis multimodal.')
        # Preserve every source column. Prefixes prevent collisions with result columns.
        result_columns = ['Baris_Dataset', 'Review_ID', 'Review_Text', 'Image_File', 'Status', 'Pesan',
                          'Sentimen_Keseluruhan', 'Skor_Model', 'Model', 'Skenario']
        for aspect in ASPECTS:
            result_columns.extend([f'{aspect}_Sentimen', f'{aspect}_Skor'])
        columns = result_columns + [f'Input_{h}' for h in headers]
        with open(report_path, 'w', encoding='utf-8-sig', newline='') as output:
            writer = csv.DictWriter(output, fieldnames=columns)
            writer.writeheader()
            for number, values in rows:
                if summary.processed >= MAX_ROWS or output.tell() >= MAX_REPORT_BYTES:
                    summary.complete = False
                    summary.message = 'Batas sesi tercapai (50.000 review atau laporan 64 MB). Pecah dataset; baris berikutnya belum dianalisis.'
                    break
                source = dict(zip(headers, values))
                text = str(source.get(text_column, '')).strip()
                review_id = normalize_review_id(source.get(id_column, '')) if id_column else ''
                product_code = str(source.get(product_column, '')).strip() if product_column else ''
                filename = str(source.get(image_column, '')).strip() if image_column else ''
                result = {f'Input_{h}': source.get(h, '') for h in headers}
                result.update(Baris_Dataset=number, Review_ID=review_id, Review_Text=text,
                              Image_File=filename, Status='Gagal', Pesan='')
                photo = None
                try:
                    if len(values) != len(headers):
                        raise ValueError('Jumlah kolom baris berbeda dari header; periksa pemisah atau tanda kutip CSV.')
                    if not text:
                        raise ValueError('Teks ulasan kosong.')
                    if len(text) > 6000:
                        raise ValueError('Teks ulasan maksimal 6.000 karakter, sama seperti mode satu ulasan.')
                    note = ''
                    if not absa_only:
                        info, note = archive.resolve(filename, review_id, product_code)
                        result['Image_File'] = info.filename
                        photo = archive.read(info)
                    prediction = predictor.predict(text, photo)
                    overall = prediction['overall']
                    result.update(Status='Berhasil', Pesan=note, Model=prediction['model'],
                                  Skenario=prediction.get('scenario', ''),
                                  Sentimen_Keseluruhan=overall['sentiment'] if overall else 'Tidak tersedia (ABSA saja)',
                                  Skor_Model=overall['score'] if overall else '')
                    for aspect in prediction['aspects']:
                        result[f'{aspect["Aspek"]}_Sentimen'] = aspect['Sentimen']
                        result[f'{aspect["Aspek"]}_Skor'] = aspect['Skor']
                    summary.succeeded += 1
                    if overall:
                        summary.sentiments[overall['sentiment']] += 1
                except MemoryError:
                    raise
                except (ValueError, OSError, zipfile.BadZipFile, RuntimeError,
                        NotImplementedError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
                    result['Status'] = 'Gagal'
                    result['Pesan'] = str(exc)
                    summary.failed += 1
                except Exception:
                    logging.getLogger(__name__).exception('Analisis batch gagal pada baris %s', number)
                    result['Status'] = 'Gagal'
                    result['Pesan'] = 'Inferensi gagal pada baris ini; periksa log aplikasi.'
                    summary.failed += 1
                finally:
                    if photo is not None:
                        photo.close()
                writer.writerow({k: spreadsheet_safe(v) for k, v in result.items()})
                summary.processed += 1
                if len(summary.preview) < 200:
                    summary.preview.append({k: result.get(k, '') for k in result_columns})
                if on_progress and (summary.processed == 1 or summary.processed % 5 == 0):
                    on_progress(summary)
    except (UnicodeError, csv.Error, ValueError, OSError, zipfile.BadZipFile) as exc:
        if not summary.processed:
            raise
        summary.complete = False
        summary.message = f'Pembacaan dataset berhenti: {exc}. Hasil yang sudah diproses tetap dapat diunduh.'
    finally:
        rows.close()
    if on_progress:
        on_progress(summary)
    return summary
