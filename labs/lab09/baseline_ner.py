"""CoNLL-2003 data, word-feature baseline and exact entity evaluation."""

from collections import Counter
from pathlib import Path
from time import perf_counter
import hashlib
import json
import os
import urllib.request

import numpy as np
import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from seqeval.metrics import precision_score, recall_score, f1_score
from seqeval.metrics.sequence_labeling import get_entities

LAB_DIR = Path(__file__).resolve().parent
ROOT = LAB_DIR.parents[1]
DATA_DIR = ROOT / 'models' / 'datasets' / 'lab09'
CHECKPOINT_DIR = ROOT / 'checkpoints' / 'lab09'
DATA_REVISION = 'e8237f8875e4ecf7f60b07ae49691b85cf893410'
DATA_URL = f'https://huggingface.co/datasets/eriktks/conll2003/resolve/{DATA_REVISION}/conll2003'
LABELS = ['O', 'B-PER', 'I-PER', 'B-ORG', 'I-ORG', 'B-LOC', 'I-LOC', 'B-MISC', 'I-MISC']
ENTITY_TYPES = ['PER', 'ORG', 'LOC', 'MISC']
SEED = 42


def load_splits():
    """Pinned Parquet data; no remote dataset-loading Python script is executed."""
    from datasets import load_dataset
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    paths = {}
    for split in ['train', 'validation', 'test']:
        path = DATA_DIR / f'conll2003-{split}.parquet'
        if not path.exists():
            temporary = path.with_suffix('.download')
            with urllib.request.urlopen(f'{DATA_URL}/{path.name}', timeout=120) as response:
                temporary.write_bytes(response.read())
            os.replace(temporary, path)
        paths[split] = str(path)
    data = load_dataset('parquet', data_files=paths, cache_dir=str(DATA_DIR / 'arrow'))
    splits = {}
    for split, expected in [('train', 14041), ('validation', 3250), ('test', 3453)]:
        rows = [dict(id=row['id'], tokens=row['tokens'],
                     labels=[LABELS[i] for i in row['ner_tags']]) for row in data[split]]
        assert len(rows) == expected
        assert all(len(r['tokens']) == len(r['labels']) > 0 for r in rows)
        assert all(all(t and y in LABELS for t, y in zip(r['tokens'], r['labels'])) for r in rows)
        splits[split] = rows
    return splits


def fingerprints():
    return {split: hashlib.sha256((DATA_DIR / f'conll2003-{split}.parquet').read_bytes()).hexdigest()
            for split in ['train', 'validation', 'test']}


def spans(labels):
    """CoNLL/seqeval chunk convention: orphan I-X starts a new X entity.

    Inclusive word boundaries. Neither model's predicted labels are repaired.
    A prediction is correct only when type, start and end all match.
    """
    return set(get_entities(labels))


def indexed_spans(sequences):
    return {(i, kind, start, end) for i, labels in enumerate(sequences)
            for kind, start, end in spans(labels)}


def prf(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    return dict(tp=tp, fp=fp, fn=fn, precision=precision, recall=recall, f1=f1)


def entity_metrics(gold, prediction):
    assert len(gold) == len(prediction)
    assert all(len(a) == len(b) for a, b in zip(gold, prediction))
    g, p = indexed_spans(gold), indexed_spans(prediction)
    result = prf(len(g & p), len(p - g), len(g - p))
    # Independent check against the standard NER metric implementation.
    for key, function in [('precision', precision_score), ('recall', recall_score), ('f1', f1_score)]:
        assert np.isclose(result[key], function(gold, prediction, zero_division=0))
    return result


def token_metrics(gold, prediction):
    g = [y for row in gold for y in row]
    p = [y for row in prediction for y in row]
    precision, recall, f1, _ = precision_recall_fscore_support(
        g, p, labels=LABELS[1:], average='micro', zero_division=0)
    return dict(accuracy=accuracy_score(g, p), precision=precision, recall=recall, f1=f1)


def grouped_entity_metrics(gold, prediction, group='type'):
    """Length FP uses predicted span length; FN uses gold span length."""
    g, p = indexed_spans(gold), indexed_spans(prediction)
    def category(span):
        return span[1] if group == 'type' else str(min(span[3] - span[2] + 1, 4))
    categories = ENTITY_TYPES if group == 'type' else ['1', '2', '3', '4']
    rows = []
    for cat in categories:
        gs, ps = {s for s in g if category(s) == cat}, {s for s in p if category(s) == cat}
        rows.append(dict(group=(cat + '+' if group == 'length' and cat == '4' else cat),
                         support=len(gs), predicted=len(ps),
                         **prf(len(gs & ps), len(ps - gs), len(gs - ps))))
    return pd.DataFrame(rows)


def word_features(words, index):
    """Only observable words; no gold labels, POS/chunk tags or test statistics."""
    word = words[index]
    result = dict(word=word.lower(), suffix2=word[-2:].lower(), suffix3=word[-3:].lower(),
                  prefix2=word[:2].lower(), uppercase=word.isupper(), titlecase=word.istitle(),
                  digit=word.isdigit(), has_digit=any(c.isdigit() for c in word),
                  has_hyphen='-' in word, length=min(len(word), 20) / 20)
    for offset, name in [(-1, 'previous'), (1, 'next')]:
        j = index + offset
        if 0 <= j < len(words):
            other = words[j]
            result.update({name: other.lower(), name + '_titlecase': other.istitle(),
                           name + '_uppercase': other.isupper()})
        else:
            result[name + '_boundary'] = True
    return result


class BaselineNER:
    def __init__(self):
        self.vectorizer = DictVectorizer(dtype=np.float32)
        self.classifier = LogisticRegression(C=1.0, solver='saga', max_iter=300,
                                             tol=1e-3, random_state=SEED)

    @staticmethod
    def sparse32(matrix):
        # SciPy may choose int64 indices; SAGA expects int32 on this dataset.
        matrix.indices = matrix.indices.astype(np.int32, copy=False)
        matrix.indptr = matrix.indptr.astype(np.int32, copy=False)
        return matrix

    def fit(self, rows):
        features = [word_features(row['tokens'], i) for row in rows for i in range(len(row['tokens']))]
        y = [label for row in rows for label in row['labels']]
        self.classifier.fit(self.sparse32(self.vectorizer.fit_transform(features)), y)
        return self

    def predict(self, rows):
        result = []
        for row in rows:
            features = [word_features(row['tokens'], i) for i in range(len(row['tokens']))]
            result.append(self.classifier.predict(self.sparse32(self.vectorizer.transform(features))).tolist())
        return result


def run_baseline(splits, reuse=True):
    import joblib
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    path = CHECKPOINT_DIR / 'baseline.joblib'
    hashes = fingerprints()
    if reuse and path.exists():
        # Only load the artifact created by this code in our own local checkpoint folder.
        payload = joblib.load(path)
        if payload['fingerprints'] != hashes:
            raise ValueError('Baseline checkpoint data mismatch')
        return payload['model'], payload['result']
    model = BaselineNER()
    start = perf_counter()
    model.fit(splits['train'])
    elapsed = perf_counter() - start
    prediction = {name: model.predict(splits[name]) for name in ['validation', 'test']}
    result = dict(training_time_sec=elapsed, prediction=prediction,
                  validation=entity_metrics([r['labels'] for r in splits['validation']], prediction['validation']),
                  test=entity_metrics([r['labels'] for r in splits['test']], prediction['test']),
                  iterations=int(max(model.classifier.n_iter_)))
    joblib.dump(dict(model=model, result=result, fingerprints=hashes), path)
    return model, result


def rare_entity_analysis(train, test, prediction):
    counts = Counter((kind, tuple(row['tokens'][start:end + 1]))
                     for row in train for kind, start, end in spans(row['labels']))
    groups = {name: [0, 0] for name in ['unseen', '1-2', '3+']}
    for row, pred in zip(test, prediction):
        predicted = spans(pred)
        for kind, start, end in spans(row['labels']):
            count = counts[kind, tuple(row['tokens'][start:end + 1])]
            name = 'unseen' if count == 0 else '1-2' if count <= 2 else '3+'
            groups[name][0] += 1
            groups[name][1] += int((kind, start, end) in predicted)
    return pd.DataFrame([dict(frequency=name, support=total, correct=correct,
                              recall=correct / total if total else 0)
                         for name, (total, correct) in groups.items()])
