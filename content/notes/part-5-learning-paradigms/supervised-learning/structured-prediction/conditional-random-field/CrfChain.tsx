import { useCallback, useMemo } from 'react'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'
import palette from '@design/palette.json'
import { forwardBackward, rankOne, viterbi, type Mat } from '../_shared/chain-crf'

const N = 6
const POSITIONS = Array.from({ length: N }, (_, i) => i + 1)

type Labels = '2' | '3'
type Rank = 'full' | 'one'
const LABEL_OPTIONS: { value: Labels; label: string }[] = [
  { value: '2', label: '2' },
  { value: '3', label: '3' },
]
const RANK_OPTIONS: { value: Rank; label: string }[] = [
  { value: 'full', label: 'full rank' },
  { value: 'one', label: 'rank 1' },
]

/**
 * A linear-chain CRF over six positions. Node potentials ψ_n come from fixed per-position evidence scaled by a strength;
 * the edge potential Ψ rewards staying on the same label. The grid shows P(Y_n = y | x); the overlays compare the
 * Viterbi path with decoding each position by its own marginal.
 */
export function CrfChain() {
  const t = useTokens()
  const { values, set } = useParams({
    evidence: 1.2,
    sticky: 1.5,
    seed: 4,
    labels: '3' as Labels,
    rank: 'full' as Rank,
  })
  const { evidence, sticky, seed, labels, rank } = values
  const k = Number(labels)

  const r = useMemo(() => {
    const ys = Array.from({ length: k }, (_, i) => i + 1)
    const g = new Generator(keyFromPath(0, seed))
    // Per-position evidence scores for each label, fixed by the seed; ψ_n(y) = exp(strength · score).
    const scores = POSITIONS.map(() => Array.from({ length: 3 }, () => item(g.normal([]))).slice(0, k))
    const psi = scores.map((row) => row.map((s) => Math.exp(evidence * s)))
    // Ψ(u, v) = e^s on the diagonal and 1 off it: a positive s favours keeping the label.
    const full: Mat = ys.map((_, u) => ys.map((__, v) => (u === v ? Math.exp(sticky) : 1)))
    const one = rankOne(full)
    const edge = Array.from({ length: N - 1 }, () => (rank === 'one' ? one : full))
    const inf = forwardBackward(psi, edge)
    const best = viterbi(psi, edge)
    const byMarginal = inf.marginals.map((m) => m.indexOf(Math.max(...m)))
    return {
      ys,
      inf,
      best,
      byMarginal,
      logZ: inf.logZ,
      agree: best.path.every((y, i) => y === byMarginal[i]),
    }
  }, [k, rank, evidence, sticky, seed])

  // z[i][j] = P(Y_{j+1} = i+1): rows are labels (row 0 at the bottom), columns positions.
  const surface = useMemo(
    () =>
      heatmap(
        r.ys.map((_, y) => r.inf.marginals.map((m) => m[y])),
        {
          x: POSITIONS,
          y: r.ys,
          smooth: 'cells',
          range: [0, 1],
          ramp: palette.sequential,
          label: '$P(Y_n = y \\mid \\mathbf{x})$',
        },
      ),
    [r],
  )

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          surface,
          lines([
            {
              name: 'Viterbi path',
              x: POSITIONS,
              y: r.best.path.map((y) => y + 1),
              colour: t.tab1,
              width: 2,
              markers: true,
            },
          ]),
          points([
            {
              name: 'most probable label per position',
              x: POSITIONS,
              y: r.byMarginal.map((y) => y + 1),
              colour: t.fg,
              symbol: 'diamond',
              size: 12,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'position $n$', limits: [0.5, N + 0.5], ticks: { interval: 1 } },
          y: { label: 'label $y$', limits: [0.5, k + 0.5], ticks: { interval: 1 } },
        },
      ),
    [surface, r, k, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Marginals and the Viterbi path on a chain"
      caption="Each column is a position $n$ and each row a label $y$; the shading (dark = probable) is the marginal $P(Y_n = y \mid \mathbf{x})$ from forward–backward. Evidence strength scales the node potentials $\psi_n$; stickiness sets the diagonal of the edge potential $\Psi$, so a large value makes neighbours agree. The orange line is the Viterbi path, the single most probable sequence; the ink diamonds pick each position's most probable label on its own, and the two can disagree. Switching $\Psi$ to its rank-1 approximation makes the positions independent: the marginals then depend only on each position's own evidence."
      controls={
        <>
          <NumberField
            label="evidence strength"
            value={evidence}
            onChange={(v) => set({ evidence: v })}
            min={0}
            max={3}
            step={0.1}
          />
          <NumberField
            label="stickiness $s$ ($\Psi$ diagonal $= e^s$)"
            value={sticky}
            onChange={(v) => set({ sticky: v })}
            min={-2}
            max={3}
            step={0.1}
          />
          <NumberField
            label="observations (seed)"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={20}
            step={1}
            integer
          />
          <Choice
            label="labels $|\mathcal{Y}|$"
            value={labels}
            options={LABEL_OPTIONS}
            onChange={(v) => set({ labels: v })}
          />
          <Choice
            label="edge potential $\Psi$"
            value={rank}
            options={RANK_OPTIONS}
            onChange={(v) => set({ rank: v })}
          />
        </>
      }
      readouts={[
        { label: 'log Z', value: formatNumber(r.logZ) },
        { label: 'P(Viterbi path | x)', value: formatNumber(Math.exp(r.best.score - r.logZ)) },
        { label: 'Viterbi vs per-position decoding', value: r.agree ? 'agree' : 'disagree' },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
