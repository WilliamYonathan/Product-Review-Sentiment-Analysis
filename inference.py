"""Inference offline dari artefak; tidak ada training atau unduhan model otomatis."""
import json
import os
import threading
from pathlib import Path

from preprocessing import ASPECTS, detect_aspects, image_array, normalize_text


def bundle_path():
    return Path(os.environ.get('FASHION_BUNDLE_DIR', Path(__file__).parent / 'artifacts'))


def bundle_status(path):
    path = Path(path)
    if not (path / 'manifest.json').is_file():
        return None, ['manifest.json']
    manifest = json.loads((path / 'manifest.json').read_text(encoding='utf-8'))
    required = ['normalization.json', 'absa/config.json', 'absa/tokenizer_config.json']
    if manifest.get('mode') == 'multimodal_absa':
        required += ['mcb/model.safetensors', 'mcb/text_config/config.json', 'mcb/tokenizer/tokenizer_config.json']
    elif manifest.get('mode') != 'absa_only':
        raise ValueError('Mode bundle tidak dikenal.')
    missing = [name for name in required if not (path / name).is_file()]
    absa = path / 'absa'
    if not any((absa / name).is_file() for name in ['model.safetensors', 'model.safetensors.index.json', 'pytorch_model.bin', 'pytorch_model.bin.index.json']):
        missing.append('absa/bobot model')
    return manifest, missing


class Predictor:
    def __init__(self, path):
        import torch
        from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer
        from safetensors.torch import load_file
        from models import IndoBERTweetSwinMCB

        self.path = Path(path)
        self.manifest, missing = bundle_status(self.path)
        if missing:
            raise FileNotFoundError('Artefak belum lengkap: ' + ', '.join(missing))
        torch.set_num_threads(max(1, int(os.environ.get('FASHION_CPU_THREADS', '2'))))
        self.lock = threading.Lock()
        self.dictionaries = json.loads((self.path / 'normalization.json').read_text(encoding='utf-8'))
        self.absa_tokenizer = AutoTokenizer.from_pretrained(self.path / 'absa', local_files_only=True)
        self.absa = AutoModelForSequenceClassification.from_pretrained(self.path / 'absa', local_files_only=True).eval()
        labels = {int(k): str(v) for k, v in self.absa.config.id2label.items()}
        if labels != {0:'Negatif', 1:'Netral', 2:'Positif', 3:'Campuran'}:
            raise ValueError('Urutan label ABSA berbeda dari notebook; periksa checkpoint ekspor.')
        self.labels = labels
        self.mcb = None
        if self.manifest['mode'] == 'multimodal_absa':
            config = AutoConfig.from_pretrained(self.path / 'mcb/text_config', local_files_only=True)
            self.tokenizer = AutoTokenizer.from_pretrained(self.path / 'mcb/tokenizer', local_files_only=True)
            self.mcb = IndoBERTweetSwinMCB(config, fusion_dim=128, dropout=0.3)
            state = load_file(str(self.path / 'mcb/model.safetensors'), device='cpu')
            self.mcb.load_state_dict(state, strict=True, assign=True)
            del state
            self.mcb.eval()
        self.absa.requires_grad_(False)
        if self.mcb is not None:
            self.mcb.requires_grad_(False)

    def predict(self, text, image=None):
        import torch
        normalized = normalize_text(text, self.dictionaries)
        if not normalized.strip():
            raise ValueError('Ulasan tidak mengandung teks setelah dibersihkan.')
        if self.mcb is not None and image is None:
            raise ValueError('Unggah foto produk untuk analisis multimodal.')
        # Cache dipakai bersama sesi; inferensi diserialkan untuk membatasi puncak RAM.
        with self.lock, torch.inference_mode():
            overall = None
            if self.mcb is not None:
                token = self.tokenizer(normalized, max_length=128, truncation=True,
                                       padding='max_length', return_tensors='pt')
                pixels = torch.from_numpy(image_array(image)).permute(2, 0, 1)
                mean = torch.tensor([.485, .456, .406]).view(3, 1, 1)
                std = torch.tensor([.229, .224, .225]).view(3, 1, 1)
                logits = self.mcb(input_ids=token['input_ids'], attention_mask=token['attention_mask'],
                                  image=((pixels - mean) / std).unsqueeze(0))
                probabilities = torch.softmax(logits.float(), dim=1)[0]
                idx = int(probabilities.argmax())
                overall = {'sentiment':['Negatif','Positif'][idx], 'score':float(probabilities[idx]),
                           'negative':float(probabilities[0]), 'positive':float(probabilities[1])}
            detected = detect_aspects(normalized)
            predictions = {}
            # Batch kecil menjaga penggunaan RAM untuk maksimal delapan aspek.
            for start in range(0, len(detected), 2):
                aspects = detected[start:start+2]
                encoded = self.absa_tokenizer([normalized]*len(aspects), aspects, padding=True,
                                             truncation='only_first', max_length=128, return_tensors='pt')
                prob = torch.softmax(self.absa(**encoded).logits.float(), dim=1)
                confidence, labels = prob.max(dim=1)
                for a, label, score in zip(aspects, labels.tolist(), confidence.tolist()):
                    predictions[a] = {'Aspek':a, 'Sentimen':self.labels[label], 'Skor':score}
            rows = [predictions.get(a, {'Aspek':a, 'Sentimen':'Tidak terdeteksi', 'Skor':None}) for a in ASPECTS]
            return {'text':text, 'normalized':normalized, 'overall':overall, 'aspects':rows,
                    'model':self.manifest.get('model_name', 'ABSA IndoBERTweet'),
                    'scenario':self.manifest.get('scenario')}
