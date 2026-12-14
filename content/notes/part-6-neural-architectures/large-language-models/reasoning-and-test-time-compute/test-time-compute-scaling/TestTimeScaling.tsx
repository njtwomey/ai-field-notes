import { useCallback, useMemo } from 'react'
import { cartesian, lines, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { passAtKExact } from 'omai-engine/metrics'
import { majorityVoteAccuracy, majorityVoteLimit, verifierCeiling, verifierSelectionAccuracy } from 'omai-engine/stats'
import { item } from 'omai-engine/tensor'

/** Coverage (pass@N): the chance that at least one of N samples is correct. */
const coverage = (p: number, n: number): number => item(passAtKExact(p, n))

const N_MAX = 256
/** About four sample counts per doubling, from 1 to N_MAX. */
const NS = [...new Set(Array.from({ length: 33 }, (_, i) => Math.round(2 ** (i / 4))))]

/** Coverage, verifier-filtered accuracy and majority-vote accuracy against the number of samples N. */
export function TestTimeScaling() {
  const t = useTokens()
  const { values, set } = useParams({ p: 0.2, m: 5, tpr: 0.95, fpr: 0.05, n: 8 })
  const { p, tpr, fpr } = values
  const m = Math.max(1, Math.round(values.m))
  const n = Math.max(1, Math.min(N_MAX, Math.round(values.n)))

  const vote = useMemo(() => NS.map((k) => majorityVoteAccuracy(k, p, m)), [p, m])
  const curves = useMemo(
    () => ({
      coverage: NS.map((k) => coverage(p, k)),
      verifier: NS.map((k) => verifierSelectionAccuracy(k, p, tpr, fpr)),
    }),
    [p, tpr, fpr],
  )
  const ceiling = verifierCeiling(p, tpr, fpr)
  const at = useMemo(
    () => ({
      coverage: coverage(p, n),
      verifier: verifierSelectionAccuracy(n, p, tpr, fpr),
      vote: majorityVoteAccuracy(n, p, m),
    }),
    [p, m, tpr, fpr, n],
  )
  const limit = majorityVoteLimit(p, m)

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'coverage $1 - (1 - p)^N$ (perfect verifier)',
              x: NS,
              y: curves.coverage,
              colour: t.tab0,
              width: 2,
            },
            { name: 'resample against an imperfect verifier', x: NS, y: curves.verifier, colour: t.tab1, width: 2 },
            { name: `majority vote (${m} wrong answers)`, x: NS, y: vote, colour: t.tab2, width: 2 },
            { name: 'one sample ($p$)', x: [1, N_MAX], y: [p, p], colour: t.muted, width: 1.5, dash: 'dashed' },
          ]),
          referenceLines({ y: [{ value: ceiling, label: 'verifier precision' }] }, { colour: t.tab1, dash: 'dotted' }),
        ],
        {
          figure: fig,
          x: { label: 'samples per problem $N$ (log scale)', scale: 'log', limits: [1, N_MAX] },
          y: { label: 'fraction of problems solved', limits: [0, 1.02] },
        },
      ),
    [curves, vote, ceiling, p, m, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Accuracy against samples per problem"
      caption={`Each sample is correct with probability $p$, independently. Coverage is the chance that at least one of $N$ samples is correct: what a perfect verifier could pick out. A real verifier accepts a correct sample with probability $\\mathrm{tpr}$ and a wrong one with probability $\\mathrm{fpr}$; picking at random among the accepted samples tends to the verifier's precision, $p\\,\\mathrm{tpr} / (p\\,\\mathrm{tpr} + (1 - p)\\,\\mathrm{fpr})$, the dotted line. The majority vote needs no verifier; it tends to 1 when $p$ exceeds each wrong answer's share $(1 - p)/m$ and to 0 otherwise, and it gets there slowly when the margin is thin. Drag the vertical line to read the curves at one $N$.`}
      controls={
        <>
          <NumberField
            label="one-sample accuracy $p$"
            value={p}
            onChange={(v) => set({ p: Math.min(0.99, Math.max(0.01, v)) })}
            min={0.01}
            max={0.99}
            step={0.01}
          />
          <NumberField
            label="distinct wrong answers $m$"
            value={m}
            onChange={(v) => set({ m: v })}
            min={1}
            max={10}
            step={1}
            integer
          />
          <NumberField
            label="verifier $\mathrm{tpr}$ (correct accepted)"
            value={tpr}
            onChange={(v) => set({ tpr: Math.min(1, Math.max(0, v)) })}
            min={0}
            max={1}
            step={0.01}
          />
          <NumberField
            label="verifier $\mathrm{fpr}$ (wrong accepted)"
            value={fpr}
            onChange={(v) => set({ fpr: Math.min(1, Math.max(0, v)) })}
            min={0}
            max={1}
            step={0.01}
          />
          <NumberField
            label="samples $N$"
            value={n}
            onChange={(v) => set({ n: v })}
            min={1}
            max={N_MAX}
            step={1}
            integer
            ladder={[1, 8, 64, 256]}
          />
        </>
      }
      readouts={[
        { label: `coverage at $N$ = ${n}`, value: formatNumber(at.coverage) },
        { label: 'with the verifier', value: formatNumber(at.verifier) },
        { label: 'majority vote', value: formatNumber(at.vote) },
        { label: 'verifier ceiling', value: formatNumber(ceiling) },
        {
          label: 'vote as $N$ grows',
          value: limit === 1 ? '→ 1' : limit === 0 ? '→ 0' : `→ ${formatNumber(limit)} (a tie)`,
        },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 300}
        narrowAspect={1.2}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab3}
            axis="x"
            value={n}
            onChange={(v) => set({ n: v })}
            min={1}
            max={N_MAX}
            step={1}
            label="$N$"
          />
        }
      />
    </FigureFrame>
  )
}
