/**
 * Small helpers of the multilabel figures: every label order of a chain, and thresholding label scores. The
 * meta-estimators themselves are omai-engine's (`classifierChain`, `ensembleOfChains`, `labelPowerset`, `rakel`).
 */

/** Every ordering of `0..n-1`, in lexicographic order. */
export function permutations(n: number): number[][] {
  if (n <= 1) return [[0].slice(0, n)]
  const out: number[][] = []
  for (const rest of permutations(n - 1))
    for (let at = 0; at <= rest.length; at++) out.push([...rest.slice(0, at), n - 1, ...rest.slice(at)])
  return out.sort((a, b) => {
    for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return a[i] - b[i]
    return 0
  })
}

/** Threshold label scores into a 0/1 matrix. */
export const decide = (scores: number[][], threshold = 0.5): number[][] =>
  scores.map((row) => row.map((v) => (v >= threshold ? 1 : 0)))
