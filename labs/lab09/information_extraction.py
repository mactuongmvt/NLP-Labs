"""ALBERT token classification, first-subword alignment and simple news IE."""

from collections import defaultdict
from pathlib import Path
from time import perf_counter
import argparse
import json
import math
import os
import platform
import random
import re

import numpy as np
import torch
from torch.utils.data import DataLoader

from baseline_ner import (ROOT, LABELS, SEED, CHECKPOINT_DIR, fingerprints,
                          entity_metrics, spans)

os.environ.setdefault('HF_HOME', str(ROOT / 'models' / 'huggingface'))
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
from transformers import (AutoTokenizer, AutoModelForTokenClassification,
                          DataCollatorForTokenClassification, get_linear_schedule_with_warmup)

MODEL_ID = 'albert/albert-base-v2'
REVISION = '8e2f239c5f8a2c0f253781ca60135db913e5c80c'
CONFIG = dict(model_id=MODEL_ID, revision=REVISION, seed=SEED, max_length=128,
              batch_size=16, epochs=3, learning_rate=2e-5, weight_decay=0.01,
              warmup_ratio=0.1, alignment='first_subword', ignore_index=-100)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def seed_everything():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


def get_tokenizer():
    return AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION, use_fast=True)


def new_model(pretrained=True):
    return AutoModelForTokenClassification.from_pretrained(
        MODEL_ID, revision=REVISION, num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)), label2id={y: i for i, y in enumerate(LABELS)})


def align_labels(word_ids, word_labels):
    """Strategy A: first piece supervised; specials/padding/other pieces = -100."""
    labels, previous = [], None
    for word_id in word_ids:
        labels.append(-100 if word_id is None or word_id == previous else LABELS.index(word_labels[word_id]))
        previous = word_id
    return labels


def encode_rows(rows, tokenizer, max_length=128):
    """Split on whole-word boundaries instead of discarding long-sentence tails.

    Label continuity is preserved across chunks; metrics are computed only after
    reassembling the original complete sentence. Context across chunks is lost.
    """
    features, metadata = [], []
    for sentence_id, row in enumerate(rows):
        words, labels = row['tokens'], row['labels']
        full = tokenizer(words, is_split_into_words=True, add_special_tokens=False,
                         truncation=False, verbose=False)
        counts = [0] * len(words)
        for word_id in full.word_ids():
            counts[word_id] += 1
        if any(count == 0 or count > max_length - 2 for count in counts):
            raise ValueError('A word cannot fit the configured token budget')
        start = 0
        while start < len(words):
            end, used = start, 0
            while end < len(words) and used + counts[end] <= max_length - 2:
                used += counts[end]
                end += 1
            encoded = tokenizer(words[start:end], is_split_into_words=True, truncation=False)
            word_ids = encoded.word_ids()
            assert len(encoded['input_ids']) <= max_length
            features.append(dict(encoded, labels=align_labels(word_ids, labels[start:end])))
            metadata.append(dict(sentence_id=sentence_id, start=start, end=end,
                                 word_ids=word_ids))
            start = end
    assert sum(sum(label != -100 for label in f['labels']) for f in features) == sum(len(r['tokens']) for r in rows)
    return features, metadata


def make_loader(features, tokenizer, batches=None):
    collator = DataCollatorForTokenClassification(tokenizer, label_pad_token_id=-100)
    return DataLoader(features, batch_sampler=batches, collate_fn=collator, num_workers=0) if batches is not None else DataLoader(
        features, batch_size=CONFIG['batch_size'], collate_fn=collator, num_workers=0)


def training_batches(features, epoch):
    """Shuffle each epoch, then group similar lengths to reduce CPU padding."""
    rng = random.Random(SEED + epoch)
    indices = list(range(len(features)))
    rng.shuffle(indices)
    ordered = []
    size = CONFIG['batch_size']
    for start in range(0, len(indices), size * 50):
        ordered.extend(sorted(indices[start:start + size * 50],
                              key=lambda i: len(features[i]['input_ids'])))
    batches = [ordered[start:start + size] for start in range(0, len(ordered), size)]
    rng.shuffle(batches)
    return batches


def predict_rows(model, rows, tokenizer, encoded=None):
    model.eval()
    features, metadata = encoded or encode_rows(rows, tokenizer, CONFIG['max_length'])
    prediction = [[None] * len(row['tokens']) for row in rows]
    cursor = 0
    with torch.inference_mode():
        for batch in make_loader(features, tokenizer):
            labels = batch.pop('labels')
            outputs = model(**{k: v.to(DEVICE) for k, v in batch.items()})
            ids = outputs.logits.argmax(-1).cpu().tolist()
            for local, predicted in enumerate(ids):
                meta = metadata[cursor]
                for pos, label in enumerate(labels[local].tolist()):
                    if label != -100:
                        word_id = meta['start'] + meta['word_ids'][pos]
                        prediction[meta['sentence_id']][word_id] = LABELS[predicted[pos]]
                cursor += 1
    assert cursor == len(features) and all(all(y is not None for y in row) for row in prediction)
    return prediction


def save_atomic(payload, path):
    temporary = path.with_suffix('.temporary')
    torch.save(payload, temporary)
    os.replace(temporary, path)


def fit_or_restore(splits, tokenizer, reuse=True):
    seed_everything()
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    best_path, resume_path = CHECKPOINT_DIR / 'albert_best.pt', CHECKPOINT_DIR / 'albert_resume.pt'
    signature = dict(config=CONFIG, fingerprints=fingerprints())
    final_path = CHECKPOINT_DIR / 'transformer_result.json'
    model = new_model().to(DEVICE)
    if reuse and final_path.exists() and best_path.exists():
        result = json.loads(final_path.read_text(encoding='utf-8'))
        if result['signature'] != signature:
            raise ValueError('Transformer checkpoint configuration or dataset mismatch')
        model.load_state_dict(torch.load(best_path, map_location=DEVICE, weights_only=True))
        model.eval()
        print('Loaded completed local run; training time is the original measured time.', flush=True)
        return model, result
    encoded = {name: encode_rows(rows, tokenizer, CONFIG['max_length']) for name, rows in splits.items()}
    print('Complete sentences:', {k: len(v) for k, v in splits.items()}, flush=True)
    print('Word-boundary chunks:', {k: len(v[0]) for k, v in encoded.items()}, flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG['learning_rate'],
                                  weight_decay=CONFIG['weight_decay'])
    steps_per_epoch = math.ceil(len(encoded['train'][0]) / CONFIG['batch_size'])
    total_steps = steps_per_epoch * CONFIG['epochs']
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * CONFIG['warmup_ratio']), total_steps)
    history, best_f1, best_epoch = [], -1.0, None
    start_epoch, next_batch, elapsed_before, loss_sum, token_count = 1, 0, 0.0, 0.0, 0
    if reuse and resume_path.exists():
        # This resume file is created locally by the training loop below.
        state = torch.load(resume_path, map_location='cpu', weights_only=False)
        if state['signature'] != signature:
            raise ValueError('Resume checkpoint configuration or dataset mismatch')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        for opt_state in optimizer.state.values():
            for key, value in opt_state.items():
                if isinstance(value, torch.Tensor):
                    opt_state[key] = value.to(DEVICE)
        scheduler.load_state_dict(state['scheduler'])
        history, best_f1, best_epoch = state['history'], state['best_f1'], state['best_epoch']
        start_epoch, next_batch = state['epoch'], state['next_batch']
        elapsed_before, loss_sum, token_count = state['elapsed'], state['loss_sum'], state['token_count']
        torch.set_rng_state(state['rng'])
        if DEVICE.type == 'cuda':
            torch.cuda.set_rng_state_all(state['cuda_rng'])
        print(f'Resuming epoch {start_epoch}, batch {next_batch}', flush=True)
        del state
    started = perf_counter()
    def checkpoint(epoch, batch):
        save_atomic(dict(signature=signature, model=model.state_dict(), optimizer=optimizer.state_dict(),
                         scheduler=scheduler.state_dict(), history=history, best_f1=best_f1,
                         best_epoch=best_epoch, epoch=epoch, next_batch=batch, loss_sum=loss_sum,
                         token_count=token_count, elapsed=elapsed_before + perf_counter() - started,
                         rng=torch.get_rng_state(),
                         cuda_rng=torch.cuda.get_rng_state_all() if DEVICE.type == 'cuda' else None), resume_path)
    for epoch in range(start_epoch, CONFIG['epochs'] + 1):
        model.train()
        batches = training_batches(encoded['train'][0], epoch)
        loader = make_loader(encoded['train'][0], tokenizer, batches=batches[next_batch:])
        for batch_index, batch in enumerate(loader, start=next_batch):
            optimizer.zero_grad(set_to_none=True)
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            output = model(**batch)
            output.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            count = (batch['labels'] != -100).sum().item()
            loss_sum += output.loss.item() * count
            token_count += count
            if (batch_index + 1) % 50 == 0 or batch_index + 1 == len(batches):
                print(f'epoch={epoch}/{CONFIG["epochs"]} batch={batch_index + 1}/{len(batches)} '
                      f'loss={loss_sum / token_count:.4f} elapsed={elapsed_before + perf_counter() - started:.0f}s', flush=True)
            if (batch_index + 1) % 100 == 0:
                checkpoint(epoch, batch_index + 1)
        prediction = predict_rows(model, splits['validation'], tokenizer, encoded['validation'])
        scores = entity_metrics([row['labels'] for row in splits['validation']], prediction)
        history.append(dict(epoch=epoch, train_loss=loss_sum / token_count, **scores))
        print(f'VALIDATION epoch={epoch}: {scores}', flush=True)
        if scores['f1'] > best_f1:
            best_f1, best_epoch = scores['f1'], epoch
            save_atomic(model.state_dict(), best_path)
        next_batch, loss_sum, token_count = 0, 0.0, 0
        checkpoint(epoch + 1, 0)
    if DEVICE.type == 'cuda':
        torch.cuda.synchronize()
    elapsed = elapsed_before + perf_counter() - started
    model.load_state_dict(torch.load(best_path, map_location=DEVICE, weights_only=True))
    prediction = {name: predict_rows(model, splits[name], tokenizer, encoded[name]) for name in ['validation', 'test']}
    result = dict(signature=signature, history=history, best_epoch=best_epoch, training_time_sec=elapsed,
                  chunks={k: len(v[0]) for k, v in encoded.items()}, prediction=prediction,
                  validation=entity_metrics([r['labels'] for r in splits['validation']], prediction['validation']),
                  test=entity_metrics([r['labels'] for r in splits['test']], prediction['test']),
                  hardware=dict(device=str(DEVICE), processor=platform.processor(), torch=torch.__version__,
                                threads=torch.get_num_threads()))
    final_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    return model, result


def structured_entities(words, labels, text=None, offsets=None):
    result = defaultdict(list)
    mapping = dict(PER='PERSON', ORG='ORGANIZATION', LOC='LOCATION', MISC='MISC')
    for kind, start, end in sorted(spans(labels), key=lambda item: item[1:]):
        value = text[offsets[start][0]:offsets[end][1]] if text is not None and offsets is not None else ' '.join(words[start:end + 1])
        result[mapping[kind]].append(value)
    return dict(result)


def extract_information(text, model, tokenizer):
    # Lightweight word/punctuation separation; preserve raw character offsets.
    matches = list(re.finditer(r"\w+(?:['’]\w+)*|[^\w\s]", text, re.UNICODE))
    if not matches:
        return {}
    words = [match.group() for match in matches]
    row = dict(tokens=words, labels=['O'] * len(words))
    labels = predict_rows(model, [row], tokenizer)[0]
    return structured_entities(words, labels, text, [(m.start(), m.end()) for m in matches])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('text', nargs='?', default='Barack Obama visited Paris.')
    args = parser.parse_args()
    seed_everything()
    tokenizer = get_tokenizer()
    model = new_model().to(DEVICE)
    path = CHECKPOINT_DIR / 'albert_best.pt'
    if not path.exists():
        raise SystemExit('Run ner_finetuning.ipynb first to train the local NER checkpoint.')
    model.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
    print(json.dumps(extract_information(args.text, model, tokenizer), ensure_ascii=False, indent=2))
