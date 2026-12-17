from typing import Union
import re 
from g2p_en import G2p
import numpy as np

SPELLED_OUT_RUN = re.compile(r"(?<!\S)(?:[a-zA-Z]\s+){7,}[a-zA-Z](?!\w)")

def is_degen(text: str) -> bool:
    from degen_guard import DegenGuard
    five_sigma_above_mean = 16.9
    return DegenGuard.check(text, window_size=1000).is_degenerate or not text.isascii() or "\n" in text or bool(SPELLED_OUT_RUN.search(text)) or len(text.split(' ')) > five_sigma_above_mean or not text.strip()

g2p = G2p()

PHONE_DEF_SIL = [
    'AA', 'AE', 'AH', 'AO', 'AW',
    'AY', 'B',  'CH', 'D', 'DH',
    'EH', 'ER', 'EY', 'F', 'G',
    'HH', 'IH', 'IY', 'JH', 'K',
    'L', 'M', 'N', 'NG', 'OW',
    'OY', 'P', 'R', 'S', 'SH',
    'T', 'TH', 'UH', 'UW', 'V',
    'W', 'Y', 'Z', 'ZH', '|'
]

def phone2id(p):
    return PHONE_DEF_SIL.index(p)

def get_ascii(transcription, max_chars=500): 
    asciis = [ord(ch) for ch in transcription]
    assert max_chars > len(asciis)
    asciis.extend([0] * (max_chars - len(asciis)))

    return np.array(asciis)

def clean_transcription(transcription): 
    transcription = str(transcription).strip()
    transcription = re.sub(r'[^a-zA-Z\- \']', '', transcription)
    transcription = transcription.replace('--', '').lower()
    transcription = transcription.replace('\n', ' ')
    return transcription

def get_phonemes(transcription):
    transcription = clean_transcription(transcription)

    phonemes = []
    for p in g2p(transcription):
        if p ==' ':
            phonemes.append('|')
        p = re.sub(r'[0-9]', '', p)  # Remove stress
        if re.match(r'[A-Z]+', p):   # Only keep phonemes
            phonemes.append(p)
    phonemes.append('|')

    return transcription, phonemes 

def per(ref, hyp, return_ci=False): 
    if not return_ci:
        total_edit_distance, n_total_words_in_ref = edit_distance(ref, hyp, return_sum=True)
        return total_edit_distance / n_total_words_in_ref
    edit_distances, word_counts = edit_distance(ref, hyp, return_sum=False)
    from shared_modules.stats import bootstrap_ci
    return bootstrap_ci(edit_distances, total=word_counts)
    
def wer(ref, hyp, return_ci=False): 
    if isinstance(ref, str) and isinstance(hyp, str):
        if return_ci:
            raise ValueError("return_ci=True requires lists of sentences.")
        ref = clean_transcription(ref)
        hyp = clean_transcription(hyp)
    elif isinstance(ref, list) and isinstance(hyp, list):
        ref = [clean_transcription(sentence) for sentence in ref]
        hyp = [clean_transcription(sentence) for sentence in hyp]
    if not return_ci:
        total_edit_distance, n_total_words_in_ref = edit_distance(ref, hyp, return_sum=True)
        return total_edit_distance / n_total_words_in_ref
    edit_distances, word_counts = edit_distance(ref, hyp, return_sum=False)
    from shared_modules.stats import bootstrap_ci
    return bootstrap_ci(edit_distances, total=word_counts)

def edit_distance(
    seq1: Union[str, list[str]],
    seq2: Union[str, list[str]],
    return_sum: bool = False
) -> Union[tuple[int, int], tuple[list[int], list[int]]]:
    """
    Computes Levenshtein distance between two strings or two lists of strings. 
    
    Example usage: 
        total_edit_distance, n_total_words_in_ref = edit_distance(ref, hyp)
    """

    def _edit_distance(s1: str, s2: str) -> tuple[int, int]:
        words1 = s1.split()
        words2 = s2.split()

        len_sent2 = len(words2)
        dold = list(range(len_sent2 + 1))
        dnew = [0] * (len_sent2 + 1)

        for i in range(1, len(words1) + 1):
            dnew[0] = i

            for j in range(1, len_sent2 + 1):
                if words1[i - 1] == words2[j - 1]:
                    dnew[j] = dold[j - 1]
                else:
                    substitution = dold[j - 1] + 1
                    insertion = dnew[j - 1] + 1
                    deletion = dold[j] + 1
                    dnew[j] = min(substitution, insertion, deletion)

            dnew, dold = dold, dnew

        return int(dold[-1]), len(words1)

    if isinstance(seq1, str) and isinstance(seq2, str):
        return _edit_distance(seq1, seq2)

    if isinstance(seq1, list) and isinstance(seq2, list):
        if len(seq1) != len(seq2):
            raise ValueError("Sentence lists must have the same length.")

        results = [_edit_distance(s1, s2) for s1, s2 in zip(seq1, seq2)]

        edit_distances = [distance for distance, _ in results]
        word_counts = [count for _, count in results]

        if return_sum: 
            return sum(edit_distances), sum(word_counts)
        return edit_distances, word_counts

    raise TypeError("Inputs must both be strings or both be lists of strings.")

def wpm(ref, utt, return_ci=False): 
    if isinstance(ref, str):
        if return_ci:
            raise ValueError("return_ci=True requires lists of sentences.")
        ref, utt = [ref], [utt]
    ref = [clean_transcription(sentence) for sentence in ref]
    word_counts = np.asarray([len(r.split()) for r in ref])
    durations_min = np.asarray(utt, dtype=float) / 60

    if not return_ci:
        return word_counts.sum() / durations_min.sum()

    from shared_modules.stats import bootstrap_ci
    return bootstrap_ci(word_counts, total=durations_min)
