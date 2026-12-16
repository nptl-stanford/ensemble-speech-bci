import numpy as np

def bootstrap_ci(distances, total=None, num_samples=10000, ci=95, return_means=False, seed=42):
    np.random.seed(seed)
    distances = np.asarray(distances, dtype=float)
    n = len(distances)
    means = []
    if total is None:
        for _ in range(num_samples):
            sample = np.random.choice(np.arange(n), size=n, replace=True)
            means.append(np.mean(distances[sample]))
        estimate = np.mean(distances)
    else:
        total = np.asarray(total, dtype=float)
        if len(total) != n:
            raise ValueError("distances and total must have the same length.")
        for _ in range(num_samples):
            sample = np.random.choice(np.arange(n), size=n, replace=True)
            means.append(np.sum(distances[sample]) / np.sum(total[sample]))
        estimate = np.sum(distances) / np.sum(total)
    lower_bound = np.percentile(means, (100 - ci) / 2)
    upper_bound = np.percentile(means, 100 - (100 - ci) / 2)
    if return_means:
        return estimate, (lower_bound, upper_bound), np.asarray(means)
    return estimate, (lower_bound, upper_bound)
    
def permutation_test(distA, lenA, distB, lenB, n_permutations=10000, two_sided=True, paired=False, seed=42):
    """
    Permutation test for difference in weighted means between two groups.
    Works for unequal group sizes using clean numpy slicing.
    """
    rng = np.random.default_rng(seed)
    distA, lenA = np.asarray(distA), np.asarray(lenA)
    distB, lenB = np.asarray(distB), np.asarray(lenB)

    # observed weighted-mean difference
    obs_diff = np.sum(distA) / np.sum(lenA) - np.sum(distB) / np.sum(lenB)
    # print(obs_diff)

    # combine all data
    all_dist = np.concatenate((distA, distB))
    all_len = np.concatenate((lenA, lenB))
    nA = len(distA)
    n_total = len(all_dist)

    perm_diffs = np.empty(n_permutations)
    if not paired: 
        for i in range(n_permutations):
            # randomly pick which indices go to A
            perm_idx = rng.permutation(n_total)
            idxA = perm_idx[:nA]
            idxB = perm_idx[nA:]
            # compute permuted difference in weighted means
            sumA = np.sum(all_dist[idxA])
            lenSumA = np.sum(all_len[idxA])
            sumB = np.sum(all_dist[idxB])
            lenSumB = np.sum(all_len[idxB])
            perm_diffs[i] = (sumA / lenSumA) - (sumB / lenSumB)
    else: 
        for i in range(n_permutations):
            swap = rng.random(nA) < 0.5 
            A_err = np.where(swap, distB, distA)
            A_ref = np.where(swap, lenB, lenA)
            B_err = np.where(swap, distA, distB)
            B_ref = np.where(swap, lenA, lenB)
            perm_diffs[i] = np.sum(A_err) / np.sum(A_ref) - np.sum(B_err) / np.sum(B_ref)

    # compute p-value
    if two_sided:
        p_value = (sum(np.abs(perm_diffs) >= abs(obs_diff)) + 1) / (n_permutations + 1)
    else:
        p_value = (sum(perm_diffs >= obs_diff) + 1) / (n_permutations + 1)

    return obs_diff, p_value

def big_permutation(distsA, lensA, distsB, lensB, n_permutations=10000, two_sided=True, seed=42, paired=False): 
    allA = []; allLenA = []
    allB = []; allLenB = []

    rng = np.random.default_rng(seed)

    for j in range(len(distsA)): 
        allA.extend(distsA[j]); allB.extend(distsB[j])
        allLenA.extend(lensA[j]); allLenB.extend(lensB[j])

    obs_diff = sum(allA) / sum(allLenA) - sum(allB) / sum(allLenB)

    perm_diffs = []
    for i in range(n_permutations): 
        if not paired: 
            permDistA = []; permDistB = []; 
            permLenA = []; permLenB = []
            for j in range(len(distsA)): 
                nA = len(distsA[j])
                all_dists = np.concatenate((distsA[j], distsB[j]))
                all_lens = np.concatenate((lensA[j], lensB[j]))

                n_total = len(all_dists)
                perm_idx = rng.permutation(n_total)
                idxA = perm_idx[:nA]; idxB = perm_idx[nA:]

                permDistA.extend(all_dists[idxA])
                permDistB.extend(all_dists[idxB])
                permLenA.extend(all_lens[idxA])
                permLenB.extend(all_lens[idxB])
            
            perm_diff = sum(permDistA) / sum(permLenA) - sum(permDistB) / sum(permLenB)
            perm_diffs.append(perm_diff)

        else: 
            permDistA = []; permDistB = []; 
            permLenA = []; permLenB = []
            for j in range(len(distsA)): 
                nA = len(distsA[j])
                swap = rng.random(nA) < 0.5  # True = swap this utterance
                A_err = np.where(swap, distsB[j], distsA[j])
                A_ref = np.where(swap, lensB[j], lensA[j])
                B_err = np.where(swap, distsA[j], distsB[j])
                B_ref = np.where(swap, lensA[j], lensB[j])

                permDistA.extend(A_err); permDistB.extend(B_err)
                permLenA.extend(A_ref); permLenB.extend(B_ref)

            perm_diff = sum(permDistA) / sum(permLenA) - sum(permDistB) / sum(permLenB)
            perm_diffs.append(perm_diff)

    if two_sided:
        p_value = np.mean(np.abs(perm_diffs) >= abs(obs_diff))
    else:
        p_value = np.mean(perm_diffs >= obs_diff)

    return obs_diff, p_value
