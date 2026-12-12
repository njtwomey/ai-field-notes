import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, contours, type Curve, heatmap, lines, type PointSet, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Select,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { applyCoveringRules, type CoveringStep, sequentialCovering } from '../_shared/covering-trace'
import { ruleText, thresholdConditions } from '../_shared/rule-conditions'
import { asGrid, boxSegments, moonRows, MOONS_X, MOONS_Y, predictionGrid } from '../_shared/rule-figures'

const NX = 61
const NY = 41
const GRID = predictionGrid(MOONS_X, MOONS_Y, NX, NY)
const MEASURES = [
  { value: 'laplace', label: 'Laplace estimate' },
  { value: 'precision', label: 'precision' },
  { value: 'm-estimate', label: 'm-estimate (m = 10)' },
  { value: 'wracc', label: 'weighted relative accuracy' },
] as const
type Measure = (typeof MEASURES)[number]['value']

const KIND: Record<CoveringStep['kind'], string> = {
  grow: 'grow: best rule at this depth',
  accept: 'accept the best rule found',
  remove: 'remove the rows it covers',
  stop: 'stop',
}

/** Box edges as one curve, each segment ended by a NaN break. */
function segmentCurve(segs: readonly { from: readonly [number, number]; to: readonly [number, number] }[]) {
  const x: number[] = []
  const y: number[] = []
  for (const s of segs) {
    x.push(s.from[0], s.to[0], Number.NaN)
    y.push(s.from[1], s.to[1], Number.NaN)
  }
  return { x, y }
}

/** Sequential covering on two moons, one search depth, acceptance or removal per step. */
export function CoveringStepper() {
  const tokens = useTokens()
  const { values, set } = useParams({ measure: 'laplace' as Measure, beam: 3, depth: 2, noise: 0.2, seed: 2 })
  const { measure, beam, depth, noise, seed } = values

  const train = useMemo(() => moonRows(`cover-${seed}`, 200, noise), [seed, noise])
  const test = useMemo(() => moonRows(`cover-test-${seed}`, 2000, noise), [seed, noise])
  const run = useMemo(
    () =>
      sequentialCovering(train.rows, train.y, thresholdConditions(train.rows, 8), {
        measure,
        measureOptions: { m: 10 },
        beam,
        maxConditions: depth,
        minSupport: 3,
        maxRules: 12,
      }),
    [train, measure, beam, depth],
  )
  const final = useMemo(() => {
    const p = applyCoveringRules(run, test.rows)
    return p.reduce((a, v, i) => a + (v === test.y[i] ? 1 : 0), 0) / test.y.length
  }, [run, test])
  const field = useMemo(() => asGrid(applyCoveringRules(run, GRID.rows), NX, NY), [run])

  const settings = `${measure}/${beam}/${depth}/${noise}/${seed}`
  const steps = run.trace
  const playback = usePlayback(steps.length, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [settings, pause, seek])
  const at = Math.min(playback.frame, steps.length - 1)
  const s = steps[at]

  // Rules accepted before this step, and the rule this step shows.
  const accepted = run.rules.filter((_, k) => steps.findIndex((t) => t.kind === 'accept' && t.rule === k) < at)
  const shown = s && (s.kind === 'grow' || s.kind === 'accept') ? s.best : null
  const active = s ? s.active : new Uint8Array(train.rows.length).fill(1)
  const inPlay = train.y.map((_, i) => i).filter((i) => active[i])
  const out = train.y.map((_, i) => i).filter((i) => !active[i])
  const covered = s && (s.kind === 'grow' || s.kind === 'accept') ? s.covered : null
  const coveredIdx = covered ? inPlay.filter((i) => covered[i]) : []
  const finished = s?.kind === 'stop'

  const surface = useMemo(
    () => [
      heatmap(field, {
        x: GRID.gx,
        y: GRID.gy,
        smooth: 'cells',
        ramp: [tokens.tab0, tokens.tab1],
        range: [0, 1],
        colourBar: false,
        opacity: 0.3,
      }),
      contours(field, { x: GRID.gx, y: GRID.gy, levels: [0.5], colour: tokens.fg, labels: false, width: 1 }),
    ],
    [field, tokens],
  )

  const build = useCallback(
    (fig: Figure) => {
      const byClass = (rows: number[], name: string, size: number): PointSet[] =>
        [0, 1].flatMap((c) => {
          const sel = rows.filter((i) => train.y[i] === c)
          return sel.length === 0
            ? []
            : [
                {
                  name: `${name}, class ${c}`,
                  x: sel.map((i) => train.x1[i]),
                  y: sel.map((i) => train.x2[i]),
                  colour: c === 1 ? tokens.tab1 : tokens.tab0,
                  size,
                },
              ]
        })
      const sets: PointSet[] = [
        ...(out.length > 0
          ? [
              {
                name: 'removed',
                x: out.map((i) => train.x1[i]),
                y: out.map((i) => train.x2[i]),
                colour: tokens.muted,
                size: 4,
              },
            ]
          : []),
        ...byClass(inPlay, 'in play', 5),
        ...byClass(coveredIdx, 'covered by the rule', 10),
      ]
      const boxes: Curve[] = []
      if (accepted.length > 0)
        boxes.push({
          name: 'accepted rules',
          ...segmentCurve(accepted.flatMap((r) => boxSegments(r.conditions, MOONS_X, MOONS_Y))),
          colour: tokens.muted,
          width: 1.2,
        })
      if (shown)
        boxes.push({
          name: 'current rule',
          ...segmentCurve(boxSegments(shown.conditions, MOONS_X, MOONS_Y)),
          colour: tokens.fg,
          width: 2.5,
        })
      return cartesian(
        [
          ...(finished ? surface : []),
          ...(sets.length > 0 ? [points(sets)] : []),
          ...(boxes.length > 0 ? [lines(boxes)] : []),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'x₁', limits: MOONS_X },
          y: { label: 'x₂', limits: MOONS_Y },
        },
      )
    },
    [train, out, inPlay, coveredIdx, accepted, shown, finished, surface, tokens],
  )

  if (!s) return null
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Separate and conquer, step by step"
      caption="Sequential covering on 200 two-moons points. Each rule starts empty; at every depth the beam search extends the kept rules by one threshold condition (x₁ or x₂ at one of 7 quantile cuts) and keeps the best few by the chosen measure; the ink box is the best rule at that depth, and the larger points are the rows in play it covers. The best rule over all depths is accepted, its covered rows leave play (grey) and the next rule is learned on what remains. Accepted rules are drawn as grey boxes. Step through with the player. Precision and the Laplace estimate accept pure boxes and end with a tail of boxes covering three or four points; the m-estimate accepts slightly impure boxes and stops earlier; weighted relative accuracy accepts two to four large, impure boxes and stops, with lower test accuracy. The shading at the last step is the finished decision list."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
            <Select label="quality measure" value={measure} options={MEASURES} onChange={(v) => set({ measure: v })} />
            <NumberField
              label="beam width"
              value={beam}
              onChange={(v) => set({ beam: v })}
              min={1}
              max={20}
              integer
              ladder={[1, 3, 10]}
            />
            <NumberField
              label="conditions per rule"
              value={depth}
              onChange={(v) => set({ depth: v })}
              min={1}
              max={4}
              integer
            />
            <NumberField
              label="moons noise"
              value={noise}
              onChange={(v) => set({ noise: v })}
              min={0}
              max={0.45}
              step={0.01}
            />
            <NumberField label="data seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
          </div>
          <Player controller={playback} stamp={(k) => `step ${k + 1} of ${steps.length}`} />
        </div>
      }
      readouts={[
        { label: 'step', value: KIND[s.kind] },
        {
          label: 'rule',
          value:
            s.kind === 'grow' || s.kind === 'accept'
              ? `${s.rule + 1}: if ${ruleText(s.best.conditions)} then class ${s.best.label}`
              : s.kind === 'stop'
                ? `${s.reason}; default class ${s.defaultLabel}`
                : `${s.removed} rows removed`,
        },
        ...(s.kind === 'grow' || s.kind === 'accept'
          ? [
              {
                label: "covered in play (rule's class : other)",
                value: `${s.best.p} : ${s.best.n}, score ${formatNumber(s.best.score)}`,
              },
            ]
          : []),
        ...(s.kind === 'grow'
          ? [
              {
                label: 'beam',
                value: s.beam.map((b) => `${ruleText(b.conditions)} (${formatNumber(b.score)})`).join('; '),
              },
            ]
          : []),
        { label: 'rows in play', value: inPlay.length },
        { label: 'test accuracy of the finished list', value: formatNumber(final) },
        { label: 'rules learned', value: run.rules.length },
      ]}
    >
      <div className="mx-auto w-full max-w-[480px]">
        <ResponsiveChart aspect={1.45} build={build} />
      </div>
    </FigureFrame>
  )
}
