import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { generate, semiSupervisedSplit, xyClasses } from 'omai-engine/data'
import { moons } from 'omai-engine/datasets'
import { harmonicLabels, spreadLabels } from 'omai-engine/learn'
import { keyFromPath } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'
import { pointAffinity } from '../_shared/graphs'

const N = 200
const SIGMA = 0.2
const K = 10
const X_RANGE: [number, number] = [-1.5, 2.5]
const Y_RANGE: [number, number] = [-1, 1.5]
const ALPHAS = [0.05, 0.2, 0.4, 0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.96, 0.98, 0.99, 0.995, 0.999]

/** The share of the points `rows` whose predicted class equals the true one (0 for no rows). */
function accuracyOf(pred: number[], truth: number[], rows: readonly number[]): number {
  return rows.length ? rows.filter((i) => pred[i] === truth[i]).length / rows.length : 0
}

/**
 * Harmonic label propagation against label spreading on two moons when some of the given labels are wrong: the
 * harmonic solution keeps every given label, label spreading may overrule one when α is near 1.
 */
export function NoisyLabels() {
  const { values: fig, set } = useParams({ alpha: 0.99, perClass: 10, flips: 4, seed: 2 })
  const { alpha, perClass, flips, seed } = fig
  const t = useTokens()

  const data = useMemo(() => {
    const d = generate(moons, { knobs: { n: N, noise: 0.1, spacing: 'random' }, key: keyFromPath(0, seed) }).data
    const rows = toArray(d.x) as number[][]
    const y = toFlat(d.y)
    const W = pointAffinity(rows, { gamma: 1 / (2 * SIGMA * SIGMA), neighbours: K })
    return { rows, y, W, px: rows.map((r) => r[0]), py: rows.map((r) => r[1]) }
  }, [seed])

  // The given labels: perClass per class, then `flips` of them (spread over the labelled list) set to the other class.
  const given = useMemo(() => {
    // The moons are balanced, so a stratified split of 2 perClass rows labels perClass of each class.
    const s = semiSupervisedSplit(xyClasses(data.rows, data.y), {
      labelled: 2 * perClass,
      key: keyFromPath(0, seed, 'split'),
    })
    const labelled = [...s.labelledIndices].sort((a, b) => a - b)
    const labels = data.y.map(() => -1)
    for (const i of labelled) labels[i] = data.y[i]
    const count = Math.min(flips, labelled.length)
    const stride = count > 0 ? Math.floor(labelled.length / count) : 1
    const flipped = Array.from({ length: count }, (_, r) => labelled[r * stride])
    for (const i of flipped) labels[i] = 1 - labels[i]
    return { labels, labelled, unlabelled: [...s.unlabelledIndices].sort((a, b) => a - b), flipped }
  }, [data, seed, perClass, flips])

  const accuracy = (pred: number[]) => accuracyOf(pred, data.y, given.unlabelled)
  const corrected = (pred: number[]) => given.flipped.filter((i) => pred[i] === data.y[i]).length

  const harmonic = useMemo(() => harmonicLabels(data.W, given.labels).labels, [data, given])
  const sweep = useMemo(
    () =>
      ALPHAS.map((a) => accuracyOf(spreadLabels(data.W, given.labels, { alpha: a }).labels, data.y, given.unlabelled)),
    [data, given],
  )
  const spread = useMemo(() => spreadLabels(data.W, given.labels, { alpha }).labels, [data, given, alpha])

  const axes = { x: { label: '$x_1$', limits: X_RANGE }, y: { label: '$x_2$', limits: Y_RANGE } }
  const panel = useCallback(
    (pred: number[], title: string) => (f: Figure) => {
      const at = (rows: number[]) => ({ x: rows.map((i) => data.px[i]), y: rows.map((i) => data.py[i]) })
      const byClass = [0, 1].map((k) => given.unlabelled.filter((i) => pred[i] === k))
      const right = given.labelled.filter((i) => !given.flipped.includes(i))
      const fixedNow = given.flipped.filter((i) => pred[i] === data.y[i])
      const stillWrong = given.flipped.filter((i) => pred[i] !== data.y[i])
      const sets = [
        ...byClass.map((rows, k) => ({
          name: `predicted ${k}`,
          ...at(rows),
          colour: k === 0 ? t.tab0 : t.tab1,
          size: 4,
        })),
        { name: 'correct given label', ...at(right), colour: t.fg, size: 8 },
        { name: 'wrong label, overruled', ...at(fixedNow), colour: t.tab2, size: 11 },
        { name: 'wrong label, kept', ...at(stillWrong), colour: t.tab7, size: 11 },
      ].filter((s) => s.x.length > 0)
      return cartesian([points(sets)], { figure: f, title, aspect: 'equal', ...axes })
    },
    [data, given, t],
  )
  const harmonicAccuracy = accuracy(harmonic)
  const buildHarmonic = useMemo(() => panel(harmonic, 'harmonic (labels clamped)'), [panel, harmonic])
  const buildSpread = useMemo(() => panel(spread, `label spreading, $\\alpha$ = ${alpha}`), [panel, spread, alpha])
  const buildSweep = useCallback(
    (f: Figure) =>
      cartesian(
        [
          lines([
            { name: 'label spreading', x: ALPHAS, y: sweep, colour: t.tab2, width: 2, markers: true },
            {
              name: 'harmonic',
              x: [0, 1],
              y: [harmonicAccuracy, harmonicAccuracy],
              colour: t.muted,
              width: 1,
              opacity: 0.7,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: f,
          title: 'accuracy against $\\alpha$',
          x: { label: '$\\alpha$', limits: [0, 1] },
          y: { label: 'accuracy on unlabelled points', limits: [0.5, 1.01] },
        },
      ),
    [sweep, harmonicAccuracy, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Label spreading overrules wrong labels"
      caption={`Two hundred points on two moons, joined by a ${K}-nearest-neighbour graph with Gaussian weights ($\\sigma$ = ${SIGMA}). A few labels per class are given, and some of them are set to the wrong class (large red or green marks). Left: the harmonic solution clamps every given label, so each wrong label claims the points around it. Middle: label spreading with the chosen $\\alpha$; a wrong label turns green when the scores spread from its correctly labelled neighbours outweigh its own label. Right: accuracy on the unlabelled points against $\\alpha$, with the harmonic solution dashed. Drag the vertical line to set $\\alpha$. With $\\alpha$ near 0.99, as Zhou et al. used, the wrong labels are overruled; small $\\alpha$ keeps every label and spreads the scores only a few steps.`}
      controls={
        <>
          <NumberField
            label="labels per class"
            value={perClass}
            onChange={(v) => set({ perClass: v })}
            min={1}
            max={30}
            step={1}
            integer
            ladder={[3, 10, 20]}
          />
          <NumberField
            label="wrong labels"
            value={flips}
            onChange={(v) => set({ flips: v })}
            min={0}
            max={10}
            step={1}
            integer
            ladder={[0, 2, 4, 8]}
          />
          <NumberField
            label="data seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'harmonic accuracy', value: formatNumber(harmonicAccuracy) },
        { label: 'spreading accuracy', value: formatNumber(accuracy(spread)) },
        { label: 'wrong labels overruled', value: `${corrected(spread)} of ${given.flipped.length}` },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <ResponsiveChart className="min-w-0" aspect={240 / 220} build={buildHarmonic} />
        <ResponsiveChart className="min-w-0" aspect={240 / 220} build={buildSpread} />
        <ResponsiveChart
          className="min-w-0"
          aspect={240 / 220}
          build={buildSweep}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={alpha}
              onChange={(v) => set({ alpha: Math.round(Math.min(0.999, Math.max(0.01, v)) * 1000) / 1000 })}
              min={0.01}
              max={0.999}
              step={0.001}
              label="α"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
