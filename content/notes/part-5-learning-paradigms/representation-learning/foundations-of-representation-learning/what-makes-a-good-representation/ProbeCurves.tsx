import { useCallback, useMemo } from 'react'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import palette from '@design/palette.json'
import {
  decisionMap,
  EXTENT,
  learningCurves,
  REPRESENTATIONS,
  type RepresentationId,
  represent,
  SIZES,
} from '../_shared/representations'

const SEED = 1
const SHOWN = 400
const LIMITS: [number, number] = [-EXTENT, EXTENT]

/** The labelled-set size on the ladder nearest to n on a log scale. */
function nearestSize(n: number): number {
  return SIZES.reduce((best, s) => (Math.abs(Math.log(s / n)) < Math.abs(Math.log(best / n)) ? s : best), SIZES[0]!)
}

/**
 * One dataset, five representations, one linear probe. Left: the class the probe predicts at each point of the input
 * plane after training on n labelled points of the chosen representation. Right: the probe's test accuracy against n for
 * every representation.
 */
export function ProbeCurves() {
  const t = useTokens()
  const { values, set } = useParams({ representation: 'raw' as RepresentationId, n: 16, noise: 0.1 })
  const { representation, n, noise } = values
  const colourOf = useMemo(
    (): Record<RepresentationId, string> => ({
      raw: t.tab2,
      angle: t.tab3,
      radius: t.tab4,
      polar: t.tab5,
      quadratic: t.tab6,
    }),
    [t],
  )

  const curves = useMemo(() => learningCurves(noise, SEED), [noise])
  const map = useMemo(() => decisionMap(representation, n, curves, SEED), [representation, n, curves])
  const sizeIndex = SIZES.indexOf(n)
  const accuracyAtN = curves.accuracy[representation][sizeIndex]
  const features = represent(representation, [[1, 1]])[0]?.length ?? 0

  const buildPlane = useCallback(
    (fig: Figure) => {
      const shown = curves.test.x.slice(0, SHOWN)
      const labels = curves.test.y.slice(0, SHOWN)
      const train = map.train.map((i) => curves.pool.x[i] ?? [0, 0])
      const trainLabels = map.train.map((i) => curves.pool.y[i] ?? 0)
      const byClass = (pts: readonly [number, number][], ys: readonly number[], c: number) =>
        pts.filter((_, i) => ys[i] === c)
      const sets = [0, 1].flatMap((c) => {
        const test = byClass(shown, labels, c)
        const lab = byClass(train, trainLabels, c)
        const colour = c === 0 ? t.tab0 : t.tab1
        const name = c === 0 ? 'disc' : 'ring'
        return [
          ...(test.length > 0
            ? [
                {
                  name: `${name}, test`,
                  x: test.map((p) => p[0]),
                  y: test.map((p) => p[1]),
                  colour,
                  size: 4,
                  opacity: 0.5,
                },
              ]
            : []),
          ...(lab.length > 0
            ? [
                {
                  name: `${name}, labelled`,
                  x: lab.map((p) => p[0]),
                  y: lab.map((p) => p[1]),
                  colour,
                  size: 11,
                  symbol: 'diamond',
                },
              ]
            : []),
        ]
      })
      return cartesian(
        [
          heatmap(map.values, {
            x: map.axis,
            y: map.axis,
            ramp: palette.sequential,
            range: [0, 1],
            opacity: 0.3,
            label: 'predicted class',
            cellText: (v) => `predicted: ${v > 0.5 ? 'ring' : 'disc'}`,
          }),
          points(sets),
        ],
        { figure: fig, x: { label: '$x_1$', limits: LIMITS }, y: { label: '$x_2$', limits: LIMITS }, aspect: 'equal' },
      )
    },
    [curves, map, t],
  )

  const buildCurves = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'chance',
              x: [SIZES[0]!, SIZES[SIZES.length - 1]!],
              y: [0.5, 0.5],
              colour: t.muted,
              dash: 'dotted',
            },
            ...REPRESENTATIONS.map((r) => ({
              name: r.label,
              x: SIZES,
              y: curves.accuracy[r.value],
              colour: colourOf[r.value],
              width: r.value === representation ? 3 : 1.5,
              markers: r.value === representation,
            })),
          ]),
          ...(accuracyAtN === undefined
            ? []
            : [points([{ name: `$n$ = ${n}`, x: [n], y: [accuracyAtN], colour: t.fg, symbol: 'diamond', size: 11 }])]),
        ],
        {
          figure: fig,
          x: { label: 'labelled points $n$', scale: 'log', limits: [3.5, 600] },
          y: { label: 'test accuracy of the linear probe', limits: [0.4, 1] },
        },
      ),
    [curves, representation, accuracyAtN, n, colourOf, t],
  )

  const chosen = REPRESENTATIONS.find((r) => r.value === representation)?.label ?? representation
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The same data in five representations, read by one linear probe"
      caption={`Points in the plane fall in two classes: a disc of radius 1.3 and a ring from radius 1.7 to 3, with Gaussian noise of standard deviation ${formatNumber(noise)} on each coordinate. The class depends only on the distance from the centre; the angle is a nuisance. Each representation is read by the same probe, a least-squares linear classifier trained on $n$ labelled points. Left: the class the probe predicts across the plane for the representation ${chosen}, trained on the $n$ points drawn as diamonds, over 400 test points. Right: test accuracy against $n$, averaged over 12 draws of the labelled points, for every representation. The raw coordinates hold all the information but no line separates the classes. The angle alone is invariant to the wrong thing and stays at chance. The radius alone is sufficient, invariant to the nuisance and linearly readable, and is above 95% accurate from four labels; radius and angle together need more labels to learn to ignore the angle, and the generic quadratic expansion more still. Drag the vertical line to change $n$.`}
      controls={
        <>
          <Choice
            label="representation"
            value={representation}
            options={REPRESENTATIONS}
            onChange={(v) => set({ representation: v })}
            width="auto"
          />
          <NumberField
            label="labelled points $n$"
            value={n}
            onChange={(v) => set({ n: nearestSize(v) })}
            min={4}
            max={512}
            integer
            log
            ladder={SIZES}
          />
          <NumberField
            label="noise $\sigma$"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={0.5}
            step={0.05}
            ladder={[0, 0.1, 0.2, 0.3, 0.5]}
          />
        </>
      }
      readouts={[
        { label: 'features', value: String(features) },
        {
          label: `test accuracy at $n$ = ${n}`,
          value: accuracyAtN === undefined ? '…' : formatNumber(accuracyAtN, { digits: 2 }),
        },
        {
          label: 'best accuracy, any $n$',
          value: formatNumber(Math.max(...curves.accuracy[representation]), { digits: 2 }),
        },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart square aspect={1} build={buildPlane} />
        <ResponsiveChart
          aspect={1}
          build={buildCurves}
          overlay={
            <DraggableLine
              axis="x"
              value={n}
              onChange={(v) => set({ n: nearestSize(v) })}
              min={4}
              max={512}
              label={`n = ${n}`}
              colour={t.tab7}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
