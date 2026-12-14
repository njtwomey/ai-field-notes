import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams } from 'omai-render/react'
import { mlp } from 'omai-engine/nn'
import { keyFromPath } from 'omai-engine/random'
import { activationPatterns, deepPlaneRegionsLowerBound, planeRegions } from '../_shared/linear-regions'

const N = 160
const CENTRES = Array.from({ length: N }, (_, i) => -1 + (2 * (i + 0.5)) / N)
const POINTS = CENTRES.flatMap((y) => CENTRES.map((x) => [x, y]))
const LIMITS: [number, number] = [-1, 1]
const large = (n: number) => (n < 1e6 ? String(n) : n.toExponential(2).replace('e+', ' × 10^'))

/** A shade per region from a hash of its number, with region boundaries left blank. */
function regionImage(ids: readonly number[]): number[][] {
  const shade = (id: number) => ((Math.imul(id + 1, 2654435761) >>> 0) % 1000) / 999
  return Array.from({ length: N }, (_, r) =>
    Array.from({ length: N }, (_, c) => {
      const id = ids[r * N + c]
      const edge = (c + 1 < N && ids[r * N + c + 1] !== id) || (r + 1 < N && ids[(r + 1) * N + c] !== id)
      return edge ? NaN : shade(id)
    }),
  )
}

/**
 * The linear regions of two randomly initialised ReLU networks on the square [−1, 1]²: one hidden layer of L·m units
 * against L hidden layers of m units, with the same number of units.
 */
export function LinearRegions() {
  const { values, set } = useParams({ width: 8, depth: 4, seed: 0 })
  const { width, depth, seed } = values
  const units = width * depth

  const result = useMemo(() => {
    const shallow = activationPatterns(mlp([2, units, 1], { key: keyFromPath(seed, 91, 0) }), POINTS)
    const deep = activationPatterns(mlp([2, ...Array(depth).fill(width), 1], { key: keyFromPath(seed, 91, 1) }), POINTS)
    return { shallow: { ...shallow, image: regionImage(shallow.ids) }, deep: { ...deep, image: regionImage(deep.ids) } }
  }, [units, width, depth, seed])

  const chart = useCallback(
    (image: number[][], title: string) => (fig: Figure) =>
      cartesian(
        [
          heatmap(image, {
            x: CENTRES,
            y: CENTRES,
            smooth: 'cells',
            ramp: palette.sequential,
            range: [0, 1],
            colourBar: false,
          }),
        ],
        {
          figure: fig,
          aspect: 'equal',
          title,
          x: { label: '$x_1$', limits: LIMITS },
          y: { label: '$x_2$', limits: LIMITS },
        },
      ),
    [],
  )
  const buildShallow = useMemo(
    () => chart(result.shallow.image, 'one hidden layer of ' + units + ' units'),
    [chart, result, units],
  )
  const buildDeep = useMemo(
    () => chart(result.deep.image, depth + ' hidden layers of ' + width + ' units'),
    [chart, result, depth, width],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Linear regions of shallow and deep ReLU networks at initialisation"
      caption="Each patch of one shade is a linear region: a set of inputs with the same pattern of active ReLU units, on which the network is a single affine function. Thin blank lines are region boundaries. Left: one hidden layer of $Lm$ units, whose regions are cut by $Lm$ straight lines. Right: $L$ hidden layers of $m$ units each, the same number of units, whose boundaries bend where they cross the boundaries of earlier layers. Both networks use the engine's default random initialisation; counts are over a 160 × 160 grid of the square."
      controls={
        <>
          <NumberField
            label="units per layer $m$"
            value={width}
            onChange={(v) => set({ width: v })}
            min={2}
            max={32}
            step={1}
            integer
            ladder={[4, 8, 16, 32]}
          />
          <NumberField
            label="hidden layers $L$"
            value={depth}
            onChange={(v) => set({ depth: v })}
            min={1}
            max={8}
            step={1}
            integer
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} max={99} step={1} integer />
        </>
      }
      readouts={[
        { label: 'regions in the square: shallow / deep', value: result.shallow.count + ' / ' + result.deep.count },
        { label: 'most regions of ' + units + ' lines in the plane', value: String(planeRegions(units)) },
        {
          label: 'Montúfar lower bound on the most regions of the deep shape',
          value: depth > 1 && width >= 2 ? large(deepPlaneRegionsLowerBound(width, depth)) : '—',
        },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" square build={buildShallow} />
        <ResponsiveChart className="min-w-0" square build={buildDeep} />
      </div>
    </FigureFrame>
  )
}
