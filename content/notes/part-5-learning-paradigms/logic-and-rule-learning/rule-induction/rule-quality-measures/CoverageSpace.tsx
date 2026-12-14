import { useCallback, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import {
  cartesian,
  contours,
  heatmap,
  lines,
  plotRectOf,
  points,
  type Layer,
  type PlotOptions,
} from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { mineAntecedents, nominalConditions, ruleText } from '../_shared/rule-conditions'
import { RULE_MEASURES, ruleQuality, type RuleMeasure } from '../_shared/rule-measures'
import { titanicRows, TITANIC_LEVELS, TITANIC_NAMES } from '../_shared/rule-figures'

const G = 61
const SHOWN: RuleMeasure[] = [
  'precision',
  'laplace',
  'm-estimate',
  'rule-accuracy',
  'wracc',
  'foil-gain',
  'likelihood-ratio',
]
const MEASURE_OPTIONS = RULE_MEASURES.filter((m) => SHOWN.includes(m.key)).map((m) => ({ value: m.key, label: m.name }))
const TARGETS = [
  { value: 1, label: 'survived' },
  { value: 0, label: 'died' },
] as const

/** Quantile levels of the finite values of a field, for its isometrics. */
function levels(z: number[][], count: number): number[] {
  const v = z
    .flat()
    .filter(Number.isFinite)
    .sort((a, b) => a - b)
  if (v.length === 0) return []
  const out: number[] = []
  for (let k = 1; k <= count; k++) {
    const q = v[Math.floor((k / (count + 1)) * (v.length - 1))]
    if (out.length === 0 || q > out[out.length - 1] + 1e-12) out.push(q)
  }
  return out
}

type Target = 0 | 1

/**
 * Coverage space of the Titanic data: every rule of at most two conditions as a point (negatives covered, positives
 * covered), the chosen measure as a field with its isometrics, and a draggable rule.
 */
type Side = 'right' | 'left' | 'top' | 'bottom'
const SIDES: Side[] = ['right', 'left', 'top', 'bottom']

/**
 * Places point labels in the plot's pixels: each label (in order) takes the first side whose box stays inside the plot
 * and misses every marker and every label already placed; a label with no free side is dropped. Sizes are estimates
 * for 10 px text (5.6 px a character, 13 px tall) and markers of radius 5.
 */
function placeLabels(
  marks: readonly { x: number; y: number }[],
  wanted: readonly { x: number; y: number; text: string }[],
  size: { width: number; height: number },
): { x: number; y: number; text: string; side: Side }[] {
  type Box = [number, number, number, number]
  const hit = (a: Box, b: Box) => a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3]
  const markBoxes: Box[] = marks.map(({ x, y }) => [x - 5, y - 5, x + 5, y + 5])
  const placed: Box[] = []
  const out: { x: number; y: number; text: string; side: Side }[] = []
  for (const w of wanted) {
    const tw = 5.6 * [...w.text].length
    const th = 13
    const gap = 7
    const boxes: Record<Side, Box> = {
      right: [w.x + gap, w.y - th / 2, w.x + gap + tw, w.y + th / 2],
      left: [w.x - gap - tw, w.y - th / 2, w.x - gap, w.y + th / 2],
      top: [w.x - tw / 2, w.y + gap, w.x + tw / 2, w.y + gap + th],
      bottom: [w.x - tw / 2, w.y - gap - th, w.x + tw / 2, w.y - gap],
    }
    const side = SIDES.find((k) => {
      const b = boxes[k]
      const inside = b[0] >= 0 && b[2] <= size.width && b[1] >= 0 && b[3] <= size.height
      const own = (m: Box) => Math.abs((m[0] + m[2]) / 2 - w.x) < 0.5 && Math.abs((m[1] + m[3]) / 2 - w.y) < 0.5
      return inside && !markBoxes.some((m) => !own(m) && hit(b, m)) && !placed.some((m) => hit(b, m))
    })
    if (side === undefined) continue
    placed.push(boxes[side])
    out.push({ ...w, side })
  }
  return out
}

export function CoverageSpace() {
  const tokens = useTokens()
  const { values, set } = useParams({ measure: 'laplace' as RuleMeasure, m: 10, target: 1 as Target })
  const { measure, m, target } = values

  const data = useMemo(() => titanicRows(), [])
  const ants = useMemo(
    () => mineAntecedents(data.rows, nominalConditions([4, 2, 2]), { minSupport: 0.01, maxLength: 2 }),
    [data],
  )
  const counts = useMemo(() => {
    const positive = data.y.map((v) => v === target)
    const P = positive.filter(Boolean).length
    const N = data.y.length - P
    const rules = ants.map((a) => {
      let p = 0
      let n = 0
      for (let i = 0; i < data.y.length; i++)
        if (a.mask[i]) {
          if (positive[i]) p++
          else n++
        }
      return { text: ruleText(a.conditions, { names: TITANIC_NAMES, levels: TITANIC_LEVELS }), p, n }
    })
    return { P, N, rules }
  }, [ants, data, target])
  const { P, N, rules } = counts

  const score = (k: RuleMeasure, p: number, n: number) => ruleQuality(k, { p, n, P, N }, { m })
  const field = useMemo(() => {
    const gx = Array.from({ length: G }, (_, i) => (N * i) / (G - 1))
    const gy = Array.from({ length: G }, (_, j) => (P * j) / (G - 1))
    const z = gy.map((p) => gx.map((n) => score(measure, p, n)))
    return { gx, gy, z, levels: levels(z, 9) }
  }, [measure, m, P, N]) // eslint-disable-line react-hooks/exhaustive-deps

  const ranked = useMemo(
    () =>
      rules
        .map((r) => ({ ...r, q: score(measure, r.p, r.n) }))
        .filter((r) => Number.isFinite(r.q))
        .sort((a, b) => b.q - a.q),
    [rules, measure, m, P, N], // eslint-disable-line react-hooks/exhaustive-deps
  )

  const [probe, setProbe] = useState<[number, number] | null>(null)
  const at: [number, number] = probe ?? [Math.round(N * 0.1), Math.round(P * 0.5)]
  const clamp = (v: number, hi: number) => Math.round(Math.min(hi, Math.max(0, v)))

  const measureName = (k: RuleMeasure) => RULE_MEASURES.find((x) => x.key === k)?.name ?? k

  const surface = useMemo(
    () => [
      heatmap(field.z, {
        x: field.gx,
        y: field.gy,
        ramp: palette.sequential,
        label: RULE_MEASURES.find((x) => x.key === measure)?.name ?? measure,
        opacity: 0.5,
      }),
      ...(field.levels.length > 0
        ? [
            contours(field.z, {
              x: field.gx,
              y: field.gy,
              levels: field.levels,
              labels: false,
              colour: tokens.fg,
              width: 1,
            }),
          ]
        : []),
    ],
    [field, measure, tokens],
  )

  const build = useCallback(
    (fig: Figure) => {
      const best = ranked.slice(0, 3)
      const shownBest = new Set(best.map((r) => r.text))
      const rest = rules.filter((r) => !shownBest.has(r.text))
      const options: PlotOptions = {
        figure: fig,
        x: { label: 'negatives covered n', limits: [0, N] },
        y: { label: 'positives covered p', limits: [0, P] },
      }
      const base: Layer[] = [
        ...surface,
        lines([{ name: 'precision = prior', x: [0, N], y: [0, P], colour: tokens.muted, dash: 'dashed' }]),
        points([
          ...(rest.length > 0
            ? [{ name: 'rules', x: rest.map((r) => r.n), y: rest.map((r) => r.p), colour: tokens.tab0 }]
            : []),
          ...(best.length > 0
            ? [{ name: 'best three', x: best.map((r) => r.n), y: best.map((r) => r.p), colour: tokens.fg, size: 10 }]
            : []),
        ]),
      ]
      // Labels placed in pixels so none crosses a point, another label or the plot's edge: the best three carry
      // their rank (the readouts spell them out), then the largest other rules their text where it fits.
      const { rect } = plotRectOf(base, options)
      const px = (r: { n: number; p: number }) => ({ x: (r.n / N) * rect.width, y: (r.p / P) * rect.height })
      const placed = placeLabels(
        rules.map(px),
        [
          ...best.map((r, k) => ({ ...px(r), text: String(k + 1) })),
          ...[...rest]
            .sort((a, b) => b.p + b.n - (a.p + a.n))
            .slice(0, 6)
            .map((r) => ({ ...px(r), text: r.text })),
        ],
        rect,
      )
      const ranks = new Set(best.map((_, k) => String(k + 1)))
      const labelSets = SIDES.flatMap((side) =>
        [true, false].map((ink) => placed.filter((l) => l.side === side && ranks.has(l.text) === ink)),
      ).filter((set) => set.length > 0)
      return cartesian(
        [
          ...base,
          ...labelSets.map((set) => {
            const ink = ranks.has(set[0].text)
            return points([
              {
                x: set.map((l) => (l.x / rect.width) * N),
                y: set.map((l) => (l.y / rect.height) * P),
                labels: set.map((l) => l.text),
                labelSize: ink ? 11 : 10,
                labelColour: ink ? tokens.fg : undefined,
                labelWeight: ink ? 'bold' : 'normal',
                labelPosition: set[0].side,
                labelOffset: set[0].side === 'right' ? [2, 0] : set[0].side === 'left' ? [-2, 0] : [0, 0],
                symbol: 'none',
              },
            ])
          }),
        ],
        options,
      )
    },
    [surface, rules, ranked, P, N, tokens],
  )

  return (
    <FigureFrame
      readouts={[
        ...SHOWN.map((k) => ({ label: measureName(k), value: formatNumber(score(k, at[1], at[0])) })).map((r) => ({
          ...r,
          group: `rule at n = ${at[0]}, p = ${at[1]}`,
        })),
        ...ranked
          .slice(0, 3)
          .map((r, k) => ({
            label: `${k + 1}. ${r.text}`,
            value: `p = ${r.p}, n = ${r.n}, ${formatNumber(r.q)}`,
          }))
          .map((r) => ({ ...r, group: 'best rules under this measure' })),
      ]}
      width="fill"
      height="auto"
      title="Rule quality measures in coverage space"
      caption={`Coverage space of the Titanic data with "${target === 1 ? 'survived' : 'died'}" as the positive class: $P = ${P}$ positives and $N = ${N}$ negatives. Each point is one rule of at most two conditions (class, sex, age), placed at the negatives $n$ and positives $p$ it covers; the three best under the chosen measure are in ink and the others blue, numbered by rank as in the readouts, and the largest other rules carry their text where it fits. The shading is the measure over the whole space and the curves are its isometrics, the rules it scores equally. The grey dashed diagonal holds rules whose precision equals the prior $P/(P + N)$. Precision's isometrics are lines through the origin, so a rule covering a few positives and no negatives beats every larger rule; the Laplace and m-estimates pivot their lines about a point below and left of the origin, which favours coverage; rule accuracy's isometrics are the 45° lines $p - n$ = constant, and weighted relative accuracy's are parallel to the diagonal, so it weighs a positive by $N$ and a negative by $P$; the m-estimate turns from precision at $m = 0$ towards weighted relative accuracy as $m$ grows. Drag the orange point to read every measure for a hypothetical rule.`}
      controls={
        <>
          <Select label="measure" value={measure} options={MEASURE_OPTIONS} onChange={(v) => set({ measure: v })} />
          <NumberField
            label="m of the m-estimate"
            value={m}
            onChange={(v) => set({ m: v })}
            min={0}
            max={200}
            step={1}
            ladder={[2, 10, 50]}
          />
          <Select label="rules predict" value={target} options={TARGETS} onChange={(v) => set({ target: v })} />
        </>
      }
    >
      <div className="flex w-full flex-col gap-3">
        <ResponsiveChart
          aspect={720 / 280}
          narrowAspect={1.4}
          build={build}
          overlay={
            <DraggablePoints
              points={[at]}
              labels={['a rule']}
              colour={tokens.tab1}
              constrain={inBox([0, N], [0, P])}
              onChange={(pts) => {
                const q = pts[0]
                if (q) setProbe([clamp(q[0], N), clamp(q[1], P)])
              }}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
