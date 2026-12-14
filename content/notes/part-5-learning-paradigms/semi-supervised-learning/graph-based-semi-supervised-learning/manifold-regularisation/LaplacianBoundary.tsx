import { useCallback, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { MathText } from '@/components/content/MathText'
import { cartesian, contours, heatmap, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  Readouts,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { generate, semiSupervisedSplit, xyClasses } from 'omai-engine/data'
import { moons } from 'omai-engine/datasets'
import { crossGram, rbfKernel } from 'omai-engine/kernels'
import { laplacianRlsAlgorithm } from 'omai-engine/learn'
import { keyFromPath, type Key } from 'omai-engine/random'
import { matmul, tensor, toArray, toFlat } from 'omai-engine/tensor'
import { runAlgorithm } from 'omai-engine/trace'

const N = 120
const N_TEST = 200
const GRAPH_SIGMA = 0.2
const X_RANGE: [number, number] = [-1.5, 2.5]
const Y_RANGE: [number, number] = [-1, 1.5]
const NX = 48
const NY = 36
const GX = Array.from({ length: NX }, (_, j) => X_RANGE[0] + ((j + 0.5) * (X_RANGE[1] - X_RANGE[0])) / NX)
const GY = Array.from({ length: NY }, (_, i) => Y_RANGE[0] + ((i + 0.5) * (Y_RANGE[1] - Y_RANGE[0])) / NY)
const GRID = GY.flatMap((gy) => GX.map((gx) => [gx, gy]))

/** Two moons with Gaussian noise of sd 0.08: the inputs as rows and the classes. */
function moonRows(key: Key, n: number): { rows: number[][]; y: number[] } {
  const d = generate(moons, { knobs: { n, noise: 0.08 }, key }).data
  return { rows: toArray(d.x) as number[][], y: toFlat(d.y) }
}

/** The share of rows whose sign of f matches the class (class 1 is f > 0). */
const signAccuracy = (f: number[], y: number[], rows: readonly number[]) =>
  rows.filter((i) => (f[i] > 0 ? 1 : 0) === y[i]).length / rows.length

/**
 * Laplacian regularised least squares on two moons with one label per class, beside the same kernel model without the
 * graph term (kernel ridge regression), with predictions on the whole plane and on a fresh test set.
 */
export function LaplacianBoundary() {
  const { values: fig, set } = useParams({ gammaI: 1000, gammaA: 0.001, lengthscale: 0.3, k: 8, perClass: 1, seed: 3 })
  const { gammaI, gammaA, lengthscale, k, perClass, seed } = fig
  const t = useTokens()
  const [probe, setProbe] = useState<[number, number]>([0.5, 0.25])

  const data = useMemo(() => {
    const d = moonRows(keyFromPath(0, seed), N)
    const test = moonRows(keyFromPath(0, seed, 'test'), N_TEST)
    return {
      rows: d.rows,
      y: d.y,
      test: test.rows,
      yTest: test.y,
      px: d.rows.map((r) => r[0]),
      py: d.rows.map((r) => r[1]),
    }
  }, [seed])
  // perClass labels of each class (the moons are balanced, so a stratified split of 2 perClass rows gives that).
  const split = useMemo(() => {
    const s = semiSupervisedSplit(xyClasses(data.rows, data.y), {
      labelled: 2 * perClass,
      key: keyFromPath(0, seed, 'split'),
    })
    const labelled = [...s.labelledIndices].sort((a, b) => a - b)
    const labels = data.y.map(() => -1)
    for (const i of labelled) labels[i] = data.y[i]
    return { labels, labelled, unlabelled: [...s.unlabelledIndices].sort((a, b) => a - b) }
  }, [data, seed, perClass])

  const fits = useMemo(() => {
    const kernel = rbfKernel({ lengthScale: lengthscale })
    const allRows = data.yTest.map((_, i) => i)
    return [0, gammaI].map((g) => {
      // The closed-form LapRLS solve on a symmetrised k-NN graph with Gaussian weights; γ_I = 0 is kernel ridge.
      const run = runAlgorithm(
        laplacianRlsAlgorithm(
          { x: data.rows, y: split.labels },
          {
            kernel: 'rbf',
            gamma: 1 / (2 * lengthscale * lengthscale),
            degree: 3,
            coef0: 1,
            gammaA,
            gammaI: g,
            nNeighbors: k,
            graphGamma: 1 / (2 * GRAPH_SIGMA ** 2),
            normalised: false,
          },
        ),
        { maxSteps: 2 },
      )
      const alpha = tensor(run.state.alpha)
      const field = toFlat(matmul(crossGram(kernel, GRID, data.rows), alpha))
      const test = toFlat(matmul(crossGram(kernel, data.test, data.rows), alpha))
      return {
        alpha,
        z: GY.map((_, i) => field.slice(i * NX, (i + 1) * NX)),
        unlabelled: signAccuracy(
          toFlat(matmul(crossGram(kernel, data.rows, data.rows), alpha)),
          data.y,
          split.unlabelled,
        ),
        test: signAccuracy(test, data.yTest, allRows),
      }
    })
  }, [data, split, k, gammaA, gammaI, lengthscale])

  const atProbe = (alpha: (typeof fits)[number]['alpha']) =>
    toFlat(matmul(crossGram(rbfKernel({ lengthScale: lengthscale }), [probe], data.rows), alpha))[0]

  const U = split.unlabelled
  const L = split.labelled
  const [rls, lap] = fits
  const ramp = useMemo(
    () => [...palette.diverging.negative, palette.diverging.midpoint[t.mode], ...palette.diverging.positive],
    [t.mode],
  )
  const surfaces = useMemo(
    () =>
      fits.map((f) => [
        heatmap(f.z, { x: GX, y: GY, ramp, centre: 0, range: [-1, 1], label: '$f(x)$', opacity: 0.55 }),
        contours(f.z, { x: GX, y: GY, levels: [0], colour: t.fg, labels: false, width: 1.5 }),
      ]),
    [fits, ramp, t.fg],
  )

  const panel = useCallback(
    (which: number, title: string, withProbe: boolean) => (fig: Figure) =>
      cartesian(
        [
          ...surfaces[which],
          points([
            { name: 'unlabelled', x: U.map((i) => data.px[i]), y: U.map((i) => data.py[i]), colour: t.muted, size: 4 },
            ...[0, 1].flatMap((c) => {
              const rows = L.filter((i) => data.y[i] === c)
              return rows.length > 0
                ? [
                    {
                      name: `labelled class ${c}`,
                      x: rows.map((i) => data.px[i]),
                      y: rows.map((i) => data.py[i]),
                      colour: c === 0 ? t.tab0 : t.tab1,
                      size: 11,
                    },
                  ]
                : []
            }),
            ...(withProbe
              ? [
                  {
                    x: [probe[0]],
                    y: [probe[1]],
                    symbol: 'none',
                    labels: ['new point'],
                    labelOffset: [8, -10] as [number, number],
                  },
                ]
              : []),
          ]),
        ],
        {
          figure: fig,
          title,
          aspect: 'equal',
          x: { label: '$x_1$', limits: X_RANGE },
          y: { label: '$x_2$', limits: Y_RANGE },
        },
      ),
    [surfaces, U, L, data, t, probe],
  )
  const buildRls = useMemo(() => panel(0, 'kernel ridge regression ($\\gamma_I = 0$)', false), [panel])
  const buildLap = useMemo(
    () => panel(1, `Laplacian RLS ($\\gamma_I$ = ${formatNumber(gammaI)})`, true),
    [panel, gammaI],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The Laplacian term bends the boundary along the moons"
      caption={`${N} points on two moons, ${perClass} labelled per class (large marks). Both panels fit $f(x) = \\sum_i \\alpha_i k(x_i, x)$ with a Gaussian kernel of lengthscale $\\ell$; the shading is $f$ and the ink line its zero level, the decision boundary. Left: $\\gamma_I = 0$, which is kernel ridge regression on the labelled points alone; its boundary is set by where the labels happen to lie. Right: the same model with the penalty $(\\gamma_I / n^2) f^\\top L f$ on a ${k}-nearest-neighbour graph over all ${N} points (Gaussian edge weights, $\\sigma$ = ${GRAPH_SIGMA}); the boundary moves into the gap between the moons. The test accuracy is on ${N_TEST} fresh points that were not in the graph, so the fitted function predicts new inputs. Drag the marker to read $f$ at any new point.`}
      controls={
        <>
          <NumberField
            label="intrinsic weight $\gamma_I$"
            value={gammaI}
            onChange={(v) => set({ gammaI: v })}
            min={1e-3}
            max={1e6}
            log
            ladder={[10, 100, 1000, 1e4]}
          />
          <NumberField
            label="ambient weight $\gamma_A$"
            value={gammaA}
            onChange={(v) => set({ gammaA: v })}
            min={1e-6}
            max={10}
            log
            ladder={[1e-4, 1e-3, 1e-2, 0.1]}
          />
          <NumberField
            label="kernel lengthscale $\ell$"
            value={lengthscale}
            onChange={(v) => set({ lengthscale: v })}
            min={0.05}
            max={5}
            step={0.05}
            ladder={[0.2, 0.3, 0.5, 1]}
          />
          <NumberField
            label="graph neighbours $k$"
            value={k}
            onChange={(v) => set({ k: v })}
            min={2}
            max={40}
            step={1}
            integer
            ladder={[4, 8, 16]}
          />
          <NumberField
            label="labels per class"
            value={perClass}
            onChange={(v) => set({ perClass: v })}
            min={1}
            max={20}
            step={1}
            integer
            ladder={[1, 2, 5]}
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
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <div className="min-w-0">
          <ResponsiveChart aspect={360 / 280} build={buildRls} />
          <p className="mt-2 text-xs font-medium">
            <MathText text="$\gamma_I = 0$ (kernel ridge)" />
          </p>
          <Readouts
            items={[
              { label: 'accuracy, unlabelled', value: formatNumber(rls.unlabelled) },
              { label: 'accuracy, test', value: formatNumber(rls.test) },
              { label: '$f$(new point)', value: formatNumber(atProbe(rls.alpha)) },
            ]}
          />
        </div>
        <div className="min-w-0">
          <ResponsiveChart
            aspect={360 / 280}
            build={buildLap}
            overlay={
              <DraggablePoints
                points={[probe]}
                labels={['new point']}
                colour={t.tab2}
                onChange={(pts) => {
                  const q = pts[0]
                  if (q) setProbe([q[0], q[1]])
                }}
              />
            }
          />
          <p className="mt-2 text-xs font-medium">with the Laplacian term</p>
          <Readouts
            items={[
              { label: 'accuracy, unlabelled', value: formatNumber(lap.unlabelled) },
              { label: 'accuracy, test', value: formatNumber(lap.test) },
              { label: '$f$(new point)', value: formatNumber(atProbe(lap.alpha)) },
            ]}
          />
        </div>
      </div>
    </FigureFrame>
  )
}
