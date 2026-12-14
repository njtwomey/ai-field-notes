import { useCallback, useMemo, useState } from 'react'
import { annotations, cartesian, lines, points } from 'omai-render/charts'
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
import { fitLineage, LINEAGE, PEOPLE, type Plane, rankTail, RELATIONS, tailMetrics } from '../_shared/family'

const QUERIES = LINEAGE.map(([h, r, t], i) => ({ value: i, label: `${PEOPLE[h]} ${RELATIONS[r]} ${PEOPLE[t]}` }))
const PAD = 1.2

/**
 * TransE on a ten-person family in two dimensions: every person is a point, every relation a translation. A triple
 * (h, r, t) scores −‖h + r − t‖, so the candidates for the tail rank by their distance from the arrow's tip.
 */
export function TripleRanking() {
  const t = useTokens()
  const { values, set } = useParams({ query: 0, seed: 1 })
  const { query, seed } = values
  const fitted = useMemo(() => fitLineage(seed), [seed])
  const [edited, setEdited] = useState<{ seed: number; plane: Plane } | null>(null)
  const plane = edited?.seed === seed ? edited.plane : fitted

  const triple = LINEAGE[query] ?? LINEAGE[0]
  const [h, r, tail] = triple
  const tip = useMemo(
    (): [number, number] => [
      plane.entities[h][0] + plane.relations[r][0],
      plane.entities[h][1] + plane.relations[r][1],
    ],
    [plane, h, r],
  )
  const ranking = useMemo(() => rankTail(plane, triple, LINEAGE), [plane, triple])
  const metrics = useMemo(() => tailMetrics(plane, LINEAGE), [plane])
  const answers = useMemo(() => new Set(LINEAGE.filter((x) => x[0] === h && x[1] === r).map((x) => x[2])), [h, r])

  // Fixed axes from the fit, so a drag does not rescale the plot.
  const box = useMemo(() => {
    const xs = fitted.entities.map((e) => e[0])
    const ys = fitted.entities.map((e) => e[1])
    const half = Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys)) / 2 + PAD
    const cx = (Math.max(...xs) + Math.min(...xs)) / 2
    const cy = (Math.max(...ys) + Math.min(...ys)) / 2
    return { x: [cx - half, cx + half] as [number, number], y: [cy - half, cy + half] as [number, number] }
  }, [fitted])

  const build = useCallback(
    (fig: Figure) => {
      const radius = Math.hypot(tip[0] - plane.entities[tail][0], tip[1] - plane.entities[tail][1])
      const angles = Array.from({ length: 97 }, (_, k) => (2 * Math.PI * k) / 96)
      const others = PEOPLE.map((_, i) => i).filter((i) => i !== h && !answers.has(i))
      const truths = [...answers]
      const at = (ids: number[], c: 0 | 1) => ids.map((i) => plane.entities[i][c])
      return cartesian(
        [
          lines([
            {
              name: 'candidates inside score higher',
              x: angles.map((a) => tip[0] + radius * Math.cos(a)),
              y: angles.map((a) => tip[1] + radius * Math.sin(a)),
              colour: t.muted,
              dash: 'dashed',
            },
          ]),
          annotations({ arrows: [{ from: plane.entities[h], to: tip, label: RELATIONS[r] }] }),
          points([
            { name: 'other people', x: at(others, 0), y: at(others, 1), colour: t.tab0, size: 9 },
            {
              name: `true tails of (${PEOPLE[h]}, ${RELATIONS[r]})`,
              x: at(truths, 0),
              y: at(truths, 1),
              colour: t.tab1,
              size: 11,
            },
            {
              name: 'head',
              x: [plane.entities[h][0]],
              y: [plane.entities[h][1]],
              colour: t.fg,
              symbol: 'diamond',
              size: 13,
            },
            {
              x: plane.entities.map((e) => e[0]),
              y: plane.entities.map((e) => e[1]),
              labels: [...PEOPLE],
              labelPosition: 'right' as const,
              labelColour: t.fg,
              symbol: 'none',
            },
          ]),
        ],
        { figure: fig, aspect: 'equal', legend: false, x: { limits: box.x }, y: { limits: box.y } },
      )
    },
    [plane, tip, h, r, tail, answers, box, t],
  )

  const onDrag = (pts: readonly (readonly [number, number])[]) => {
    const entities = pts.slice(0, PEOPLE.length).map((p): [number, number] => [p[0], p[1]])
    const moved = pts[PEOPLE.length]
    const relations = plane.relations.map((v): [number, number] => [v[0], v[1]])
    if (moved && (Math.abs(moved[0] - tip[0]) > 1e-9 || Math.abs(moved[1] - tip[1]) > 1e-9))
      relations[r] = [moved[0] - entities[h][0], moved[1] - entities[h][1]]
    setEdited({ seed, plane: { entities, relations } })
  }

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Ranking the tail of a triple"
      caption={`TransE fitted in two dimensions to 14 triples about a family (parentOf and grandparentOf). Each person is a point and each relation a translation: the arrow runs from the head (diamond) to head + relation, and a candidate tail scores minus its distance from the arrow's tip. Candidates inside the dashed circle outrank the true tail. Orange points are every true tail of the query's head and relation; the raw rank counts them as competitors, the filtered rank does not. Drag any person, or the arrow's tip to change the relation's vector (the head and the tip have green handles), and watch the ranks and the scores over all 14 triples change. Because Ann and Bob are both parents of Cara and Dev, the fit places Cara and Dev close together, and the arrow cannot point at one without the other.`}
      controls={
        <>
          <Select label="query triple" value={query} options={QUERIES} onChange={(v) => set({ query: v })} />
          <NumberField
            label="seed of the fit (resets the drags)"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={999}
            integer
          />
        </>
      }
      readouts={[
        { label: 'score $-\\|h + r - t\\|$', value: formatNumber(ranking.scores[tail], { digits: 3 }) },
        { label: 'raw rank of the tail', value: `${ranking.raw} of ${PEOPLE.length}` },
        { label: 'filtered rank', value: `${ranking.filtered}` },
        { label: 'filtered MRR, all 14 tail queries', value: formatNumber(metrics.mrr, { digits: 3 }) },
        { label: 'Hits@1', value: formatNumber(metrics.hits1, { digits: 3 }) },
      ]}
    >
      <div className="mx-auto w-full max-w-xl">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={[...plane.entities, tip]}
              constrain={inBox(box.x, box.y)}
              onChange={onDrag}
              colour={(i) => (i === PEOPLE.length || i === h ? t.tab2 : answers.has(i) ? t.tab1 : t.tab0)}
              labels={[...PEOPLE, `tip of ${PEOPLE[h]} + ${RELATIONS[r]}`]}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
