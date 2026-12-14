import { useCallback, useMemo } from 'react'
import { categorical, Generator, keyFromPath } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'
import { cartesian, type Curve, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const M = 1000
const POSITIVE_SCORE = 2
// Popularity-rank bins [1], [2, 3], [4, 7], …, [512, 1000]: equal widths on a log scale.
const BIN_STARTS = Array.from({ length: 10 }, (_, b) => 2 ** b)
const binOf = (rank: number) => Math.min(9, Math.floor(Math.log2(rank)))
const BIN_X = BIN_STARTS.map((lo, b) => Math.log10(Math.sqrt(lo * Math.min(M, 2 ** (b + 1) - 1))))
const X_RANGE: [number, number] = [0, 3]
const Y_RANGE: [number, number] = [0.01, 1000]
const REFERENCE_X = [0, 3]
const REFERENCE_Y = [1, 1]

/** Scores of the catalogue's M negatives for one query, independent of popularity. */
function drawScores(seed: number, spread: number): number[] {
  const r = new Generator(keyFromPath(0, seed))
  return Array.from({ length: M }, () => spread * item(r.normal([])))
}

/**
 * Expected push-down −∂L/∂s_j on each negative under sampled softmax, by Monte Carlo with common random numbers for the
 * plain and the logQ-corrected loss, summed per popularity bin and divided by the full softmax's exact push-down.
 */
function simulate(scores: number[], alpha: number, m: number, seed: number) {
  const weights = Array.from({ length: M }, (_, j) => (j + 1) ** -alpha)
  const total = weights.reduce((a, b) => a + b, 0)
  const q = weights.map((w) => w / total)
  const expS = scores.map((s) => Math.exp(s))
  const ePos = Math.exp(POSITIVE_SCORE)

  // Full softmax over the positive and all M negatives.
  const zFull = ePos + expS.reduce((a, b) => a + b, 0)
  const fullBins = Array<number>(10).fill(0)
  expS.forEach((e, j) => (fullBins[binOf(j + 1)] += e / zFull))
  const fullLoss = -Math.log(ePos / zFull)

  const trials = Math.max(200, Math.min(4000, Math.round(80000 / m)))
  // Every trial's m negatives at once, drawn from q.
  const draws = categorical(keyFromPath(0, seed), q, [trials, m]).data
  const plainBins = Array<number>(10).fill(0)
  const fixedBins = Array<number>(10).fill(0)
  let plainLoss = 0
  let fixedLoss = 0
  for (let t = 0; t < trials; t++) {
    const sample = draws.subarray(t * m, (t + 1) * m)
    let dPlain = ePos
    let dFixed = ePos
    for (const j of sample) {
      dPlain += expS[j]
      dFixed += expS[j] / (m * q[j])
    }
    for (let k = 0; k < m; k++) {
      const j = sample[k]
      plainBins[binOf(j + 1)] += expS[j] / dPlain
      fixedBins[binOf(j + 1)] += expS[j] / (m * q[j]) / dFixed
    }
    plainLoss += Math.log(dPlain) - POSITIVE_SCORE
    fixedLoss += Math.log(dFixed) - POSITIVE_SCORE
  }
  const ratio = (bins: number[]) => bins.map((v, b) => Math.max(Y_RANGE[0], v / trials / fullBins[b]))
  return {
    plain: ratio(plainBins),
    fixed: ratio(fixedBins),
    fullLoss,
    plainLoss: plainLoss / trials,
    fixedLoss: fixedLoss / trials,
    topShare: q.slice(0, 10).reduce((a, b) => a + b, 0),
  }
}

/** Sampled softmax on a Zipf catalogue: how the logQ correction removes the popularity bias of sampled negatives. */
export function LogQCorrectionDemo() {
  const t = useTokens()
  const { values, set } = useParams({ logM: 4, alpha: 1, spread: 1, seed: 1 })
  const m = 2 ** values.logM
  const scores = useMemo(() => drawScores(values.seed, values.spread), [values.seed, values.spread])
  const r = useMemo(() => simulate(scores, values.alpha, m, values.seed + 7), [scores, values.alpha, m, values.seed])

  const series = useMemo(
    (): Curve[] => [
      {
        name: 'full softmax',
        x: REFERENCE_X,
        y: REFERENCE_Y,
        colour: t.muted,
        width: 1,
        opacity: 0.7,
        dash: 'dashed',
      },
      { name: 'sampled, no correction', x: BIN_X, y: r.plain, colour: t.tab0, width: 2 },
      { name: 'sampled, logQ-corrected', x: BIN_X, y: r.fixed, colour: t.tab1, width: 2 },
    ],
    [r, t],
  )
  const build = useCallback(
    (fig: Figure) =>
      cartesian([lines(series)], {
        figure: fig,
        x: { label: '$\\log_{10}$ popularity rank (1 = most popular)', limits: X_RANGE },
        y: { label: 'push-down ÷ full softmax', limits: Y_RANGE, scale: 'log' },
      }),
    [series],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The logQ correction removes the popularity bias"
      caption="A catalogue of 1000 negatives has Zipf popularity $q_j \propto \mathrm{rank}^{-\alpha}$ and scores that ignore popularity; the positive scores 2. Each line shows, per popularity bin, the expected push-down on the negatives' scores under sampled softmax with $m$ negatives drawn from $q$, divided by the push-down of the full softmax. The grey dashed line at 1 is the full softmax. Without the correction (blue) the ratio grows in proportion to $q_j$, so the most popular items are pushed down far too hard. With the correction (orange) the ratio tends to 1 as $m$ grows. At small $m$ the corrected pushes still follow popularity, because a softmax over a few candidates gives almost all of its push to whichever negative was drawn."
      controls={
        <>
          <NumberField
            label="sampled negatives $m$"
            value={values.logM}
            onChange={(v) => set({ logM: v })}
            min={0}
            max={10}
            step={1}
            integer
            format={(v) => String(2 ** v)}
            draftText={(v) => String(2 ** v)}
            parse={(text) => {
              const n = Number(text)
              return text.trim() === '' || !Number.isFinite(n) || n <= 0 ? null : Math.round(Math.log2(n))
            }}
          />
          <NumberField
            label="Zipf exponent $\alpha$"
            value={values.alpha}
            onChange={(v) => set({ alpha: v })}
            min={0}
            max={1.5}
            step={0.05}
          />
          <NumberField
            label="score spread $\sigma$"
            value={values.spread}
            onChange={(v) => set({ spread: v })}
            min={0}
            max={2}
            step={0.1}
          />
          <NumberField
            label="seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            integer
            slider={false}
          />
        </>
      }
      readouts={[
        { label: 'popularity share of the top 10 items', value: formatNumber(r.topShare) },
        { label: 'full loss', value: formatNumber(r.fullLoss) },
        { label: 'expected sampled loss, no correction', value: formatNumber(r.plainLoss) },
        { label: 'expected sampled loss, corrected', value: formatNumber(r.fixedLoss) },
      ]}
    >
      <ResponsiveChart aspect={720 / 320} narrowAspect={1.2} build={build} />
    </FigureFrame>
  )
}
