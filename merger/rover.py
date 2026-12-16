from typing import List, Dict, Optional, Tuple
from shared_modules.io import txt2list, list2csv, list2txt
from shared_modules.edit_distance import wer
import re
import argparse

def _align_sequences(
    ref_words: List[str], hyp_words: List[str]
) -> List[Tuple[Optional[int], Optional[int]]]:
    """
    Alignment between two word sequences.
    Returns a list of (ref_idx, hyp_idx) where either index may be None
    to indicate a gap (insertion/deletion).
    """
    m, n = len(ref_words), len(hyp_words)

    # DP tables
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    bp: List[List[Optional[Tuple[int, int]]]] = [[None] * (n + 1) for _ in range(m + 1)]

    # initialization (edit distance)
    for i in range(1, m + 1):
        dp[i][0] = i
        bp[i][0] = (i - 1, 0)
    for j in range(1, n + 1):
        dp[0][j] = j
        bp[0][j] = (0, j - 1)

    # fill
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost_sub = dp[i - 1][j - 1] + (0 if ref_words[i - 1] == hyp_words[j - 1] else 1)
            cost_del = dp[i - 1][j] + 1
            cost_ins = dp[i][j - 1] + 1

            best = min(cost_sub, cost_del, cost_ins)
            dp[i][j] = best
            if best == cost_sub:
                bp[i][j] = (i - 1, j - 1)
            elif best == cost_del:
                bp[i][j] = (i - 1, j)
            else:
                bp[i][j] = (i, j - 1)

    # traceback
    i, j = m, n
    alignment: List[Tuple[Optional[int], Optional[int]]] = []
    while not (i == 0 and j == 0):
        pi, pj = bp[i][j]
        if pi == i - 1 and pj == j - 1:
            alignment.append((i - 1, j - 1))      # match / substitute
        elif pi == i - 1 and pj == j:
            alignment.append((i - 1, None))       # deletion in hyp (gap in hyp)
        elif pi == i and pj == j - 1:
            alignment.append((None, j - 1))       # insertion in hyp (gap in ref)
        i, j = pi, pj  

    alignment.reverse()
    return alignment


def rover(hypotheses: List[str], weights: Optional[List[float]] = None) -> str:
    """
    Timestamp-free ROVER implementation.
    """
    if not hypotheses:
        return ""

    if weights is None:
        weights = [1.0] * len(hypotheses)
    if len(weights) != len(hypotheses):
        raise ValueError("weights must have same length as hypotheses")

    tokenized: List[List[str]] = [hyp.split() for hyp in hypotheses]

    # Confusion network
    cn = []
    total_weight = 0.0

    # Initialize CN with first hypothesis
    first_tokens = tokenized[0]
    w0 = weights[0]
    total_weight += w0
    for tok in first_tokens:
        cn.append({tok: w0, None: 0.0})

    # Iteratively merge other hypotheses
    for k in range(1, len(tokenized)):
        toks = tokenized[k]
        w = weights[k]
        # For alignment, use current argmax as representative for each slot
        ref_words: List[str] = []
        for slot in cn:
            best_word = None
            best_score = -1.0
            for word, score in slot.items():
                if word is None:
                    continue
                if score > best_score:
                    best_word, best_score = word, score
            ref_words.append(best_word or "")  # fall back to "" if empty
        
        alignment = _align_sequences(ref_words, toks)
        new_cn: List[Dict[Optional[str], float]] = []
        cn_idx = 0
        for i, j in alignment:
            if i is not None and j is not None:
                # Aligned word to existing slot
                slot = cn[cn_idx].copy()
                word = toks[j]
                slot[word] = slot.get(word, 0.0) + w
                new_cn.append(slot)
                cn_idx += 1

            elif i is not None and j is None:
                # Existing slot, hyp has deletion -> add EPS weight
                slot = cn[cn_idx].copy()
                slot[None] = slot.get(None, 0.0) + w
                new_cn.append(slot)
                cn_idx += 1

            elif i is None and j is not None:
                # Insertion: new slot. All previous systems effectively had EPS here.
                word = toks[j]
                slot = {None: total_weight, word: w}
                new_cn.append(slot)

        # If we didn't consume all old CN slots (e.g. trailing deletions),
        # carry them over unchanged.
        while cn_idx < len(cn):
            new_cn.append(cn[cn_idx])
            cn_idx += 1

        cn = new_cn
        total_weight += w

    # Decode the confusion network with voting
    consensus_tokens: List[str] = []
    for slot in cn:
        # Best non-eps word
        best_word = None
        best_score = -1.0
        for word, score in slot.items():
            if word is None:
                continue
            if score > best_score:
                best_word, best_score = word, score
        eps_score = slot.get(None, 0.0)

        # Emit token only if it beats deletion
        if best_word is not None and best_score > eps_score:
            consensus_tokens.append(best_word)

    return " ".join(consensus_tokens)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--load_dir", type=str)
    parser.add_argument("--save_dir", type=str)
    parser.add_argument("--ground_truth", type=str, default=None)
    parser.add_argument("--participant", type=str, default="")
    args = parser.parse_args()
        
    transcriptions = []; output_sequences = []
    for seed in range(args.seed*10 - 9, args.seed*10 + 1):
        transcriptions.append(txt2list(f"{args.load_dir}/test/transcriptions/seed_{seed}.txt"))
    for trial in range(len(transcriptions[0])):
        candidates = [transcription[trial] for transcription in transcriptions]
        output_sequences.append(rover(candidates))

    list2txt(output_sequences, f"{args.save_dir}/rover/seed_{args.seed}.txt")

    print(f"Saved to {args.save_dir}/rover/seed_{args.seed}.txt")
    if args.ground_truth is not None: 
        ground_truth = txt2list(args.ground_truth)
        print(f"Baseline WER: {100*wer(ground_truth, transcriptions[0])}")
        print(f"ROVER WER:    {100*wer(ground_truth, output_sequences)}")
    if args.participant == 't15':
        list2csv(output_sequences, f"{args.save_dir}/rover/seed_{args.seed}.csv")