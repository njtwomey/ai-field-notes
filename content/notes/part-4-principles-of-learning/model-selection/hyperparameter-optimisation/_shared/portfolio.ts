import { argmin, asTensor, mean, min, minimum, reshape, take, toFlat } from 'omai-engine/tensor'
import { rankdata } from 'omai-engine/stats'

/**
 * Portfolios of configurations chosen on several tuning tasks (Feurer, Springenberg and Hutter, 2015; Feurer et al.,
 * 2022): a table of losses with one row per candidate configuration and one column per task, and the greedy
 * construction that adds, k times, the candidate that most lowers the mean over tasks of the best member's loss.
 * Composed from tensor reductions; an uncovered task counts the largest loss in the table.
 */
type Table = readonly (readonly number[])[]

/** The greedy portfolio of size k: the members in the order they were added, and the loss after each addition. */
export function greedyPortfolio(table: Table, k: number): { order: number[]; loss: number[] } {
  const t = asTensor(table.map((r) => [...r]))
  const worst = Math.max(...table.flat())
  let best = asTensor(new Array<number>(table[0].length).fill(worst))
  const order: number[] = []
  const loss: number[] = []
  for (let s = 0; s < k; s++) {
    // The mean over tasks of min(best so far, candidate) for every candidate; members already in score their own loss.
    const scores = toFlat(mean(minimum(t, best), 1))
    order.forEach((c) => (scores[c] = Infinity))
    const pick = toFlat(argmin(asTensor(scores)))[0]
    best = reshape(minimum(best, take(t, [pick], 0)), [-1])
    order.push(pick)
    loss.push(scores[pick])
  }
  return { order, loss }
}

/** The mean over tasks of the best member's loss. */
export function portfolioLoss(table: Table, members: readonly number[]): number {
  return toFlat(mean(min(take(asTensor(table.map((r) => [...r])), [...members], 0), 0)))[0]
}

/**
 * Leave-one-task-out assessment: for each task, the greedy portfolio built on the other tasks, and the best loss its
 * first s members reach on the task left out (loss[task][s]); mean[s] averages that over the tasks.
 */
export function leaveOneTaskOut(table: Table, k: number): { order: number[][]; loss: number[][]; mean: number[] } {
  const T = table[0].length
  const order: number[][] = []
  const loss: number[][] = []
  for (let held = 0; held < T; held++) {
    const others = table.map((row) => row.filter((_, j) => j !== held))
    const p = greedyPortfolio(others, k)
    order.push(p.order)
    let best = Infinity
    loss.push(p.order.map((c) => (best = Math.min(best, table[c][held]))))
  }
  return { order, loss, mean: Array.from({ length: k }, (_, s) => loss.reduce((a, row) => a + row[s], 0) / T) }
}

/** The candidates ordered by their rank averaged over the tasks (ties share their mean rank), best first. */
export function averageRankOrder(table: Table): number[] {
  const T = table[0].length
  const n = table.length
  const total = new Array<number>(n).fill(0)
  for (let j = 0; j < T; j++) toFlat(rankdata(table.map((row) => row[j]))).forEach((r, c) => (total[c] += r))
  return Array.from({ length: n }, (_, c) => c).sort((a, b) => total[a] - total[b] || a - b)
}
