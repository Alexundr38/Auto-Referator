import re
from pymorphy3 import MorphAnalyzer
from collections import Counter

morph = MorphAnalyzer()

def lemmatize_text(text: str) -> list:
    words = re.findall(r'[а-яё\d]+', text.lower())
    lemmas = []
    for w in words:
        parsed = morph.parse(w)[0]
        lemmas.append(parsed.normal_form)
    return lemmas


def rouge_1(lemmas_ref: list, lemmas_cand: list) -> float:
    ref_counts = Counter(lemmas_ref)
    cand_counts = Counter(lemmas_cand)
    intersection = sum((ref_counts & cand_counts).values())
    precision = intersection / sum(cand_counts.values()) if sum(cand_counts.values()) > 0 else 0
    recall = intersection / sum(ref_counts.values()) if sum(ref_counts.values()) > 0 else 0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def rouge_2(lemmas_ref: list, lemmas_cand: list) -> float:
    bigrams_ref = [(lemmas_ref[i], lemmas_ref[i+1]) for i in range(len(lemmas_ref)-1)]
    bigrams_cand = [(lemmas_cand[i], lemmas_cand[i+1]) for i in range(len(lemmas_cand)-1)]
    ref_counts = Counter(bigrams_ref)
    cand_counts = Counter(bigrams_cand)
    intersection = sum((ref_counts & cand_counts).values())
    precision = intersection / sum(cand_counts.values()) if sum(cand_counts.values()) > 0 else 0
    recall = intersection / sum(ref_counts.values()) if sum(ref_counts.values()) > 0 else 0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def rouge_l(lemmas_ref: list, lemmas_cand: list) -> float:
    n, m = len(lemmas_ref), len(lemmas_cand)
    dp = [[0] * (m+1) for _ in range(n+1)]
    for i in range(n):
        for j in range(m):
            if lemmas_ref[i] == lemmas_cand[j]:
                dp[i+1][j+1] = dp[i][j] + 1
            else:
                dp[i+1][j+1] = max(dp[i][j+1], dp[i+1][j])
    lcs = dp[n][m]
    precision = lcs / m if m > 0 else 0
    recall = lcs / n if n > 0 else 0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def compute_rouge(abstracts: list, refs: list):
    all_rouge1_f = []
    all_rouge2_f = []
    all_rougeL_f = []
    for abs_text, ref_text in zip(abstracts, refs):
        lemmas_ref = lemmatize_text(ref_text)
        lemmas_abs = lemmatize_text(abs_text)
        all_rouge1_f.append(rouge_1(lemmas_ref, lemmas_abs))
        all_rouge2_f.append(rouge_2(lemmas_ref, lemmas_abs))
        all_rougeL_f.append(rouge_l(lemmas_ref, lemmas_abs))
    return all_rouge1_f, all_rouge2_f, all_rougeL_f