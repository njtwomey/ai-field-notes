import { useCallback, useMemo, useState } from 'react'
import { cartesian, contours, heatmap, lines, points, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import palette from '@design/palette.json'
import {
  ascent,
  PREDICATES,
  proofAt,
  scoreGrid,
  START,
  TARGET,
  type Template,
  type Templates,
  TEMPLATES,
} from '../_shared/soft-unification'

const LIMIT = 3
const AXIS = Array.from({ length: 31 }, (_, i) => -LIMIT + (2 * LIMIT * i) / 30)
const KEEP = inBox([-LIMIT + 0.05, LIMIT - 0.05], [-LIMIT + 0.05, LIMIT - 0.05])
const snap = (v: number) => Math.round(v * 20) / 20
const fmt = (v: number) => formatNumber(v, { digits: 3 })
const MOVING: { value: Template; label: string }[] = [
  { value: '#1', label: '#1 (head)' },
  { value: '#2', label: '#2 (first body atom)' },
  { value: '#3', label: '#3 (second body atom)' },
]

/**
 * Soft unification in a neural theorem prover: the proof score of grandpaOf(abe, bart) through the rule template
 * #1(X,Y) :- #2(X,Z), #3(Z,Y), as the three template vectors move in a 2-d embedding plane beside the fixed predicates.
 */
export function SoftUnification() {
  const t = useTokens()
  const { values, set } = useParams({ mu: 1, moving: '#2' as Template, rate: 0.5, steps: 20 })
  const { mu, moving, rate, steps } = values
  const [templates, setTemplates] = useState<Templates>(START)
  const colour: Record<Template, string> = useMemo(() => ({ '#1': t.tab0, '#2': t.tab1, '#3': t.tab2 }), [t])

  const proof = useMemo(() => proofAt(mu, templates), [mu, templates])
  const grid = useMemo(() => scoreGrid(mu, templates, moving, AXIS), [mu, templates, moving])
  const path = useMemo(() => ascent(mu, templates, rate, steps), [mu, templates, rate, steps])
  const bottleneck = TEMPLATES.reduce((a, b) => (proof.unify[b] < proof.unify[a] ? b : a))

  const buildPlane = useCallback(
    (fig: Figure) => {
      const names = Object.keys(PREDICATES)
      const arrows = TEMPLATES.flatMap((s) => {
        const [gx, gy] = proof.gradient[s]
        const norm = Math.hypot(gx, gy)
        if (norm < 1e-9) return []
        const [x, y] = templates[s]
        return [{ from: [x, y] as [number, number], to: [x + gx, y + gy] as [number, number], magnitude: norm }]
      })
      return cartesian(
        [
          heatmap(grid, {
            x: AXIS,
            y: AXIS,
            ramp: palette.sequential,
            range: [0, 1],
            label: `proof score as ${moving} moves`,
          }),
          contours(grid, { x: AXIS, y: AXIS, levels: [0.25, 0.5, 0.75, 0.9], colour: t.muted, width: 1 }),
          lines(
            TEMPLATES.map((s) => ({
              name: `${s} under gradient ascent`,
              x: path.x[s],
              y: path.y[s],
              colour: colour[s],
              width: 2,
              dash: 'dashed' as const,
            })),
          ),
          ...(arrows.length ? [vectorField(arrows, { colour: t.fg, width: 2, head: 8 })] : []),
          points([
            {
              name: 'predicates',
              x: names.map((n) => PREDICATES[n]?.[0] ?? 0),
              y: names.map((n) => PREDICATES[n]?.[1] ?? 0),
              labels: names,
              labelPosition: 'bottom',
              colour: t.fg,
              symbol: 'diamond',
              size: 11,
            },
            {
              name: 'template labels',
              x: TEMPLATES.map((s) => templates[s][0]),
              y: TEMPLATES.map((s) => templates[s][1]),
              labels: [...TEMPLATES],
              labelPosition: 'top',
              labelOffset: [0, -6],
              colour: t.fg,
              symbol: 'none',
            },
          ]),
        ],
        {
          figure: fig,
          title: 'embedding plane',
          aspect: 'equal',
          legend: false,
          x: { label: 'embedding dimension 1', limits: [-LIMIT, LIMIT] },
          y: { label: 'embedding dimension 2', limits: [-LIMIT, LIMIT] },
        },
      )
    },
    [grid, path, proof, templates, moving, colour, t],
  )

  const buildAscent = useCallback(
    (fig: Figure) => {
      const index = path.score.map((_, i) => i)
      return cartesian(
        [
          lines([
            ...TEMPLATES.map((s) => ({
              name: `unify ${s} with ${TARGET[s]}`,
              x: index,
              y: path.unify[s],
              colour: colour[s],
              width: 2,
            })),
            { name: 'proof score (the minimum)', x: index, y: path.score, colour: t.fg, width: 3, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          title: 'gradient ascent on the log proof score',
          x: { label: 'step', limits: [0, Math.max(1, index.length - 1)] },
          y: { label: 'score', limits: [0, 1.02] },
        },
      )
    },
    [path, colour, t],
  )

  const rule = `${proof.decoded['#1']}(X,Y) :- ${proof.decoded['#2']}(X,Z), ${proof.decoded['#3']}(Z,Y)`
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Soft unification: proving grandpaOf(abe, bart) with a rule template"
      caption={`The knowledge base holds fatherOf(abe, homer), parentOf(homer, bart) and grandpaOf(clancy, lisa); the prover has one rule template #1(X,Y) :- #2(X,Z), #3(Z,Y), whose three predicate vectors are learnable. Every symbol is a point in a 2-d embedding plane: the fixed predicates are ink diamonds, the template vectors coloured handles. Drag the handles. Two symbols unify with score $\\exp(-d^2/2\\mu^2)$ at distance $d$, so the query's proof scores the minimum of three unifications: #1 with grandpaOf, #2 with fatherOf and #3 with parentOf (the constants are far apart and match only themselves). The heatmap shows the proof score as the template chosen under "heatmap follows" moves, the others held. The ink arrow is the gradient of the proof score: it reaches only the template with the lowest unification score. Dashed paths are plain gradient ascent on the log proof score from the current positions; the lower chart shows each unification score and the proof score along them.`}
      controls={
        <>
          <Choice label="heatmap follows" options={MOVING} value={moving} onChange={(v) => set({ moving: v })} />
          <NumberField
            label="kernel width μ"
            value={mu}
            onChange={(v) => set({ mu: v })}
            min={0.2}
            max={2}
            step={0.05}
            ladder={[0.5, 0.71, 1, 1.5]}
          />
          <NumberField
            label="ascent steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={0}
            max={200}
            step={1}
            integer
            ladder={[5, 20, 60]}
          />
          <NumberField
            label="learning rate"
            value={rate}
            onChange={(v) => set({ rate: v })}
            min={0.01}
            max={2}
            step={0.05}
            ladder={[0.1, 0.5, 1]}
          />
        </>
      }
      readouts={[
        { label: 'proof score', value: fmt(proof.score) },
        ...TEMPLATES.map((s) => ({ label: `unify ${s} with ${TARGET[s]}`, value: fmt(proof.unify[s]) })),
        { label: 'bottleneck (receives the gradient)', value: bottleneck },
        { label: 'decoded rule', value: rule },
      ]}
    >
      <ResponsiveChart
        square
        build={buildPlane}
        overlay={
          <DraggablePoints
            points={TEMPLATES.map((s) => [...templates[s]] as [number, number])}
            constrain={KEEP}
            onChange={(pts) =>
              setTemplates((prev) => {
                const next = { ...prev }
                TEMPLATES.forEach((s, i) => {
                  const p = pts[i]
                  if (p) next[s] = [snap(p[0]), snap(p[1])]
                })
                return next
              })
            }
            colour={(i) => colour[TEMPLATES[i] ?? '#1']}
            labels={TEMPLATES.map((s) => `template vector ${s}`)}
          />
        }
      />
      <ResponsiveChart aspect={720 / 240} narrowAspect={1.4} build={buildAscent} />
    </FigureFrame>
  )
}
