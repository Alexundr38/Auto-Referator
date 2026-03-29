import re
from typing import List

from pymorphy3 import MorphAnalyzer
from src.extractor import extract
from src.scorer import compute_rouge

ADD_SCORE = 0.7
ADD_SCORE_MULTY = 0.3


STOP_WORDS = set([
    "и", "в", "во", "на", "с", "со", "как", "а", "но", "или", "для", "по",
    "же", "из", "за", "под", "над", "к", "у", "о", "об", "бы", "что", "это",
    "этот", "эта", "эти", "тот", "та", "те", "все", "всё", "весь", "который",
    "которое", "которая", "которые", "так", "также", "ещё", "уже", "даже",
    "только", "если", "чтобы", "будет", "было", "были", "быть", "этих", "тех",
    "них", "вам", "нас", "вас", "им", "его", "её", "их", "мой", "твой", "свой",
    "наш", "ваш", "один", "одна", "одно", "одни", "два", "две", "три", "четыре",
    "пять", "больше", "меньше", "очень", "также", "тоже", "кто", "что", "где",
    "когда", "почему", "зачем", "как", "такой", "такая", "такое", "такие"
])


def split_sentences(text: str) -> List[str]:
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    sentences = [s.strip() for s in sentences if s.strip()]
    return sentences


def tokenize_words(text: str) -> List[str]:
    words = re.findall(r'[а-яё\d]+', text.lower(), re.IGNORECASE)
    return words


def lemmatize_words(words: List[str], morph: MorphAnalyzer) -> List[str]:
    lemmas = []
    for w in words:
        parsed = morph.parse(w)[0]
        lemmas.append(parsed.normal_form)
    return lemmas


def compute_word_frequencies(sentences_lem: List[List[str]]) -> dict:
    freq = {}
    for sent_lem in sentences_lem:
        for w in sent_lem:
            if w not in STOP_WORDS:
                freq[w] = freq.get(w, 0) + 1
    return freq


def score_sentences(sentences_lem: List[List[str]], word_freq: dict) -> List[float]:
    scores = []
    add_score = ADD_SCORE
    for sent_lem in sentences_lem:
        score = sum(word_freq.get(w, 0) for w in sent_lem if w not in STOP_WORDS) * (1 + add_score)
        scores.append(score)
        add_score *= ADD_SCORE_MULTY
    return scores


def summarize_text(text: str, max_len: int = 300, morph: MorphAnalyzer = None) -> str:
    if not text or not text.strip():
        return ""

    sentences = split_sentences(text)
    if not sentences:
        return ""

    if len(sentences) == 1:
        return sentences[0][:max_len]

    tokenized_sentences = [tokenize_words(s) for s in sentences]

    if morph is None:
        lemmatized_sentences = tokenized_sentences
    else:
        lemmatized_sentences = [lemmatize_words(tokens, morph) for tokens in tokenized_sentences]

    word_freq = compute_word_frequencies(lemmatized_sentences)
    scores = score_sentences(lemmatized_sentences, word_freq)

    indexed = list(enumerate(scores))
    indexed.sort(key=lambda x: x[1], reverse=True)

    selected_indices = []
    current_len = 0
    for idx, _ in indexed:
        sent_len = len(sentences[idx])
        if current_len + sent_len <= max_len:
            selected_indices.append(idx)
            current_len += sent_len

    summary_parts = []
    for idx in selected_indices:
        sent = sentences[idx]
        summary_parts.append(sent)

    summary = " ".join(summary_parts).strip()
    return summary


def build_abstracts(texts: List[str], max_len: int = 300) -> List[str]:
    morph = MorphAnalyzer()

    abstracts = []
    for t in texts:
        abstract = summarize_text(t, max_len, morph)
        abstracts.append(abstract)
    return abstracts


if __name__ == "__main__":
    # f = open('rouges.txt', 'w')
    # for i in range(10):
    data = extract(1)
    # ADD_SCORE -= 0.1

    refs = [current_data['summary'] for current_data in data]
    texts = [current_data['text'] for current_data in data]

    abstracts = build_abstracts(texts, max_len=300)

    all_rouge1_f, all_rouge2_f, all_rougeL_f = compute_rouge(refs, abstracts)
    # for rouge1_f, rouge2_f, rougeL_f in zip(all_rouge1_f, all_rouge2_f, all_rougeL_f):
    #     f.write(f'{rouge1_f},{rouge2_f},{rougeL_f}\n')

    for i, (original, abstract, ref, rouge1_f, rouge2_f, rougeL_f) in enumerate(zip(texts, abstracts, refs, all_rouge1_f, all_rouge2_f, all_rougeL_f), 1):
        print(f"Текст {i} (длина текста: {len(original)}, длина реферата: {len(abstract)}, длина оригинального реферата {len(ref)})\nРеферат: {abstract}\nОригинал: {ref}")
        print(f"ROUGE-1: {rouge1_f:.4f}")
        print(f"ROUGE-2: {rouge2_f:.4f}")
        print(f"ROUGE-L: {rougeL_f:.4f}")