import { useCallback, useMemo } from 'react'
import { cartesian, heatmap, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, softmax, toFlat } from 'omai-engine/tensor'
import palette from '@design/palette.json'
import { forwardBackward, viterbi, type Mat, type Vec } from '../_shared/chain-crf'

const N = 30
const K = 3
const POSITIONS = Array.from({ length: N }, (_, n) => n + 1)
const LABELS = Array.from({ length: K }, (_, k) => k)

const argmax = (v: Vec) => v.indexOf(Math.max(...v))

/**
 * Stage one scores each position on its own; stage two is a chain CRF whose node potentials are those scores and whose
 * edge potential couples neighbours. Forward–backward then propagates each position's uncertainty along the chain.
 */
export function ScoreSmoothing() {
  const t = useTokens()
  const { values, set } = useParams({ signal: 1.2, stay: 0.85, coupling: 1, seed: 4 })
  const { signal, stay, coupling, seed } = values

  const r = useMemo(() => {
    const g = new Generator(keyFromPath(0, seed))
    // True labels: a Markov chain that stays in its label with probability `stay`.
    const truth: number[] = [Math.floor(item(g.uniform([])) * K)]
    for (let n = 1; n < N; n++) {
      const prev = truth[n - 1]
      truth.push(item(g.uniform([])) < stay ? prev : (prev + 1 + Math.floor(item(g.uniform([])) * (K - 1))) % K)
    }
    // Stage one: per-position class probabilities from noisy scores, independent across positions.
    const scores: Vec[] = truth.map((tr) => LABELS.map((k) => (k === tr ? signal : 0) + item(g.normal([]))))
    const flat = toFlat(softmax(scores, 1))
    const stage1: Vec[] = truth.map((_, n) => flat.slice(n * K, (n + 1) * K))
    // Stage two: ψ_n = stage-one probabilities; Ψ(u, v) = exp(w [u = v]). The generating chain's own log-odds of
    // staying is the natural weight; the coupling field scales it (0 = no structure, 1 = matched, > 1 = over-smooth).
    const matched = Math.log(stay / ((1 - stay) / (K - 1)))
    const w = coupling * matched
    const edge: Mat = LABELS.map((u) => LABELS.map((v) => Math.exp(u === v ? w : 0)))
    const edges = Array.from({ length: N - 1 }, () => edge)
    const inference = forwardBackward(stage1, edges)
    const path = viterbi(stage1, edges).path
    const accuracy = (pred: number[]) => pred.filter((p, n) => p === truth[n]).length / N
    return {
      truth,
      stage1,
      marginals: inference.marginals,
      acc1: accuracy(stage1.map(argmax)),
      accMarginal: accuracy(inference.marginals.map(argmax)),
      accViterbi: accuracy(path),
      w,
    }
  }, [signal, stay, coupling, seed])

  // Heatmap rows are labels (row 0 at the bottom) and columns positions: z[k][n].
  const panel = useCallback(
    (title: string, probs: Vec[]) => (fig: Figure) =>
      cartesian(
        [
          heatmap(
            LABELS.map((k) => probs.map((p) => p[k])),
            { x: POSITIONS, y: LABELS, smooth: 'cells', range: [0, 1], ramp: palette.sequential, label: 'probability' },
          ),
          points([{ name: 'true label', x: POSITIONS, y: r.truth, colour: t.fg, symbol: 'diamond', size: 10 }]),
        ],
        {
          figure: fig,
          title,
          x: { label: 'position n', limits: [0.5, N + 0.5] },
          y: { label: 'label', limits: [-0.5, K - 0.5], ticks: { interval: 1 } },
        },
      ),
    [r.truth, t],
  )
  const buildStage1 = useMemo(() => panel('stage one: per-position class probabilities', r.stage1), [panel, r.stage1])
  const buildStage2 = useMemo(
    () => panel('stage two: CRF marginals P(Y_n | whole sequence)', r.marginals),
    [panel, r.marginals],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Scores in, uncertainty propagated"
      caption="Stage one classifies each position on its own, giving noisy class probabilities (top). Stage two is a chain CRF whose node potentials are those probabilities and whose edge potential rewards staying in the same label; forward–backward turns them into marginals that use the whole sequence (bottom). Diamonds mark the true labels. Isolated stage-one mistakes are corrected by their neighbours. Here the CRF weights are set from the generating chain rather than learned, and the coupling slider scales them: 0 removes the structure, values above 1 over-smooth and erase short runs."
      controls={
        <>
          <NumberField
            label="stage-one signal strength"
            value={signal}
            onChange={(v) => set({ signal: v })}
            min={0.2}
            max={3}
            step={0.1}
          />
          <NumberField
            label="P(label stays the same)"
            value={stay}
            onChange={(v) => set({ stay: v })}
            min={0.34}
            max={0.98}
            step={0.01}
          />
          <NumberField
            label="CRF coupling (× matched weight)"
            value={coupling}
            onChange={(v) => set({ coupling: v })}
            min={0}
            max={3}
            step={0.1}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={30} step={1} integer />
        </>
      }
      readouts={[
        { label: 'stage one alone', value: `${formatNumber(100 * r.acc1)}%` },
        { label: 'CRF marginals', value: `${formatNumber(100 * r.accMarginal)}%` },
        { label: 'CRF Viterbi path', value: `${formatNumber(100 * r.accViterbi)}%` },
        { label: 'edge weight w', value: formatNumber(r.w) },
      ]}
    >
      <div className="flex flex-col gap-4">
        <ResponsiveChart aspect={720 / 220} narrowAspect={1.6} build={buildStage1} />
        <ResponsiveChart aspect={720 / 220} narrowAspect={1.6} build={buildStage2} />
      </div>
    </FigureFrame>
  )
}
