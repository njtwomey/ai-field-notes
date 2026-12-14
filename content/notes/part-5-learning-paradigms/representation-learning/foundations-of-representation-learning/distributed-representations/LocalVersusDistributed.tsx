import { useCallback, useMemo, useState } from 'react'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import palette from '@design/palette.json'
import {
  AXIS,
  clipToSquare,
  type CodeMap,
  defaultLines,
  defaultPrototypes,
  distributedMap,
  localMap,
  maxRegions,
  type Point2,
} from '../_shared/codes'

const BOX = inBox([-1, 1], [-1, 1])
const LIMITS: [number, number] = [-1, 1]

/**
 * A distributed code against a local code with the same number of units. Left: n binary features, each the side of a
 * draggable line, give every region of the arrangement its own n-bit code. Right: n draggable prototypes, each point
 * coded one-hot by its nearest, give n regions.
 */
export function LocalVersusDistributed() {
  const t = useTokens()
  const { values, set } = useParams({ n: 3, showCodes: true as boolean })
  const { n, showCodes } = values
  const [moved, setMoved] = useState<{ lines: Record<number, Point2[]>; prototypes: Record<number, Point2[]> }>({
    lines: {},
    prototypes: {},
  })
  const ends = useMemo(() => moved.lines[n] ?? defaultLines(n), [moved, n])
  const prototypes = useMemo(() => moved.prototypes[n] ?? defaultPrototypes(n), [moved, n])

  const distributed = useMemo(() => distributedMap(ends), [ends])
  const local = useMemo(() => localMap(prototypes), [prototypes])

  const codeLabels = useCallback(
    (map: CodeMap) =>
      showCodes
        ? [
            points([
              {
                name: 'codes',
                x: map.labels.map((l) => l.x),
                y: map.labels.map((l) => l.y),
                labels: map.labels.map((l) => l.text),
                labelPosition: 'inside',
                labelColour: t.fg,
                labelSize: n > 4 ? 9 : 11,
                symbol: 'none',
              },
            ]),
          ]
        : [],
    [showCodes, n, t],
  )

  const buildDistributed = useCallback(
    (fig: Figure) => {
      const segments = Array.from({ length: n }, (_, i) =>
        clipToSquare(ends[2 * i] ?? [0, 0], ends[2 * i + 1] ?? [1, 0]),
      )
      return cartesian(
        [
          heatmap(distributed.values, {
            x: AXIS,
            y: AXIS,
            ramp: palette.sequential,
            range: [0, Math.max(n, 1)],
            opacity: 0.55,
            label: 'active features',
            cellText: (v) => `${v} of ${n} features active`,
          }),
          lines(
            segments.flatMap((s, i) =>
              s === undefined
                ? []
                : [
                    {
                      name: `feature ${i + 1}`,
                      x: [s[0][0], s[1][0]],
                      y: [s[0][1], s[1][1]],
                      colour: t.fg,
                      width: 2,
                    },
                  ],
            ),
          ),
          ...codeLabels(distributed),
        ],
        {
          figure: fig,
          x: { label: 'input $x_1$', limits: LIMITS },
          y: { label: 'input $x_2$', limits: LIMITS },
          aspect: 'equal',
        },
      )
    },
    [distributed, ends, n, codeLabels, t],
  )

  const buildLocal = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(local.values, {
            x: AXIS,
            y: AXIS,
            ramp: palette.sequential,
            range: [0, Math.max(n - 1, 1)],
            opacity: 0.55,
            label: 'nearest prototype',
            cellText: (v) => `nearest prototype: ${v + 1}`,
          }),
          ...codeLabels(local),
        ],
        {
          figure: fig,
          x: { label: 'input $x_1$', limits: LIMITS },
          y: { label: 'input $x_2$', limits: LIMITS },
          aspect: 'equal',
        },
      ),
    [local, n, codeLabels],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title={`Regions told apart by ${n} units: distributed against local`}
      caption={`Inputs are points in the square. Left, a distributed code: each of ${n} binary features records which side of one line a point lies on, so a point's code is an ${n}-bit vector and every region cut out by the lines has its own code. Shading counts the active features. Right, a local code: each of ${n} units is a prototype, and a point activates only the unit of its nearest prototype, so the code is one-hot and there are ${n} regions. With the same number of units the distributed code separates ${distributed.regions} regions in view, against ${local.regions} for the local code. Lines in general position cut the plane into at most $1 + n + n(n - 1)/2$ regions, ${maxRegions(n)} for $n$ = ${n}, out of the $2^n$ = ${2 ** n} codes the features could take; in $d$ input dimensions the count grows as $n^d$. Drag the line endpoints or the prototypes.`}
      controls={
        <>
          <NumberField label="units $n$" value={n} onChange={(v) => set({ n: v })} min={1} max={6} step={1} integer />
          <Toggle label="show codes" value={showCodes} onChange={(v) => set({ showCodes: v })} />
        </>
      }
      readouts={[
        { label: 'regions, distributed', value: String(distributed.regions) },
        { label: 'most possible with $n$ lines', value: String(maxRegions(n)) },
        { label: 'codes, $2^n$', value: String(2 ** n) },
        { label: 'regions, local', value: String(local.regions) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          square
          aspect={1}
          build={buildDistributed}
          overlay={
            <DraggablePoints
              points={ends}
              labels={ends.map(
                (_, j) => `feature ${Math.floor(j / 2) + 1}, ${j % 2 === 0 ? 'first' : 'second'} point of its line`,
              )}
              colour={t.tab0}
              constrain={BOX}
              onChange={(pts) =>
                setMoved((m) => ({ ...m, lines: { ...m.lines, [n]: pts.map((p): Point2 => [p[0], p[1]]) } }))
              }
            />
          }
        />
        <ResponsiveChart
          square
          aspect={1}
          build={buildLocal}
          overlay={
            <DraggablePoints
              points={prototypes}
              labels={prototypes.map((_, j) => `prototype ${j + 1}`)}
              colour={t.tab0}
              constrain={BOX}
              onChange={(pts) =>
                setMoved((m) => ({ ...m, prototypes: { ...m.prototypes, [n]: pts.map((p): Point2 => [p[0], p[1]]) } }))
              }
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
