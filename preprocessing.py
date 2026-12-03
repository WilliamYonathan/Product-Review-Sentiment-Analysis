"""Urutan preprocessing mengikuti cell 44–75, 78, 82, dan 158 notebook."""
import csv
import json
import re
from pathlib import Path

import emoji
import numpy as np
from PIL import Image, ImageOps

RULES = json.loads((Path(__file__).parent / 'assets/notebook_rules.json').read_text(encoding='utf-8'))
kecuali = set(RULES['kecuali'])
ASPECTS = list(RULES['aspek_kata'])


def hapus_duplikat(teks):
    def ganti(m):
        kata = m.group(0)
        if kata.lower() in kecuali:
            return kata
        kata = re.sub(r'([A-Za-z])\1{2,}', r'\1', kata, flags=re.IGNORECASE)
        return re.sub(r'([A-Za-z])\1+$', r'\1', kata, flags=re.IGNORECASE)
    return re.sub(r'[A-Za-z]+', ganti, teks)


def _dictionary(path, delimiter, slang=None, formal=None):
    import pandas as pd
    table = pd.read_csv(path, sep=delimiter)
    if len(table.columns) < 2:
        raise ValueError(f'Kolom kamus tidak lengkap: {path}')
    slang, formal = slang or table.columns[0], formal or table.columns[1]
    result = {}
    for s, f in zip(table[slang], table[formal]):
        if pd.isna(s) or pd.isna(f):
            continue
        s, f = str(s).strip().lower(), str(f).strip().lower()
        if s and f and s != f and len(s) > 1 and ' ' not in s:
            result[s] = f
    return result



def build_normalization(dataset_dir):
    dataset_dir = Path(dataset_dir)
    # Ejaan nama TSV dipertahankan sesuai path pada notebook yang dilampirkan.
    one = _dictionary(dataset_dir / 'colloquial-indonesian-lexicon.csv', ',', 'slang', 'formal')
    two = _dictionary(dataset_dir / 'inforformal-formal-Indonesian-dictionary.tsv', '\t')
    first = {**two, **one}
    first = {k: re.sub(r'\s+', ' ', re.sub(r'[^\w\s]|_', ' ', v)).strip() for k, v in first.items()}
    for k in ['ga', 'gak', 'gk', 'ngga', 'nggak', 'ngak', 'engga', 'tdk', 'ngk', 'nggk', 'nga', 'tida']:
        first[k] = 'tidak'
    first.update({'bb':'berat badan','tb':'tinggi badan','co':'teman','ok':'oke',
                  'packing':'kemasan','guys':'teman','pengen':'ingin','huhu':'sedih',
                  'so':'sangat','kg':'kilogram','30s':'30','anjay':'mantap','gada':'tidak ada',
                  'gda':'tidak ada','gaada':'tidak ada','gausah':'tidak perlu','gausa':'tidak perlu',
                  'gapernah':'tidak pernah','njir':'woi','langnan':'langganan'})
    second = first.copy()
    second.update({'disini':'di sini','dimana':'di mana','gue':'saya','dah':'sudah',
                   'kaya':'seperti','kayak':'seperti','kayaknya':'sepertinya','bang':'abang','soalnya':'karena'})
    for k in ['minta', 'make', 'up']:
        second.pop(k, None)
    return {'first_pass': first, 'second_pass': second}


def normalize_text(text, dictionaries):
    text = hapus_duplikat(str(text)).lower()
    text = emoji.replace_emoji(text, replace='')
    text = re.sub(r'\s+', ' ', re.sub(r'[^\w\s]|_', ' ', text)).strip()
    # Notebook menormalisasi dua kali, dengan kamus berbeda pada pass kedua.
    for key in ['first_pass', 'second_pass']:
        text = ' '.join(dictionaries[key].get(word, word) for word in text.split())
    return text


def detect_aspects(normalized):
    detected = []
    for aspect in ASPECTS:
        words = list(dict.fromkeys(RULES['aspek_kata'][aspect] + RULES['koreksi'].get(aspect, [])))
        if re.search(r'\b(?:' + '|'.join(map(re.escape, words)) + r')\b', normalized):
            detected.append(aspect)
    return detected


def image_array(image):
    # Tidak menambahkan crop/augmentasi/EXIF transpose yang tidak ada saat training.
    image = ImageOps.autocontrast(image.convert('RGB')).resize((224, 224))
    return np.array(image, dtype=np.float32) / 255.0
