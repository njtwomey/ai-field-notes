import { useCallback, useMemo } from 'react'
import { generate } from 'omai-engine/data'
import { moons } from 'omai-engine/datasets'
import { rbfKernel } from 'omai-engine/kernels'
import { keyFromPath } from 'omai-engine/random'
import { svc } from 'omai-engine/svm'
import { toArray, toFlat } from 'omai-engine/tensor'
import { cartesian, contours, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const TEST = 2000
const GRID = 70
const X_RANGE: [number, number] = [-1.6, 2.6]
const Y_RANGE: [number, number] = [-1.2, 1.7]

const fmt = (v: number) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—')
const spaced = ([a, b]: [number, number]) => Array.from({ length: GRID }, (_, i) => a + ((b - a) * i) / (GRID - 1))

/**
 * A kernel SVM is a compression scheme: retraining it on its support vectors alone returns the same classifier, and
 * that classifier is correct on every training point outside the support set. The figure fits the SVM on all the
 * points, refits it on the support vectors, and compares the two.
 */
export function SupportVectorCompression() {
  const t = useTokens()
  const { values, set } = useParams({ noise: 0.2, C: 10, lengthscale: 0.5, m: 200, seed: 1 })
  const { noise, C, lengthscale, m, seed } = values
  const grid = useMemo(() => {
    const xs = spaced(X_RANGE)
    const ys = spaced(Y_RANGE)
    const rows: number[][] = []
    for (const y of ys) for (const x of xs) rows.push([x, y])
    return { xs, ys, points: rows }
  }, [])
  const r = useMemo(() => {
    const draw = (part: string, n: number) =>
      generate(moons, { knobs: { n, noise }, key: keyFromPath(0, 'compression', seed, part) }).data
    const train = draw('train', m)
    const test = draw('test', TEST)
    // The C-SVC with the Gaussian kernel exp(−‖x − x′‖² / (2ℓ²)).
    const machine = svc.with({ C, kernel: rbfKernel({ lengthScale: lengthscale }) })
    const rows = toArray(train.x) as number[][]
    const labels = toFlat(train.y)
    const full = machine.fit({ x: rows, y: labels })
    const kept = [...full.params.supportIndex]
    const refit = machine.fit({ x: kept.map((i) => rows[i]), y: kept.map((i) => labels[i]) })
    const inSet = new Set(kept)
    const testLabels = toFlat(test.y)
    const fullTest = toFlat(full.predict(test.x))
    const refitTest = toFlat(refit.predict(test.x))
    const refitTrain = toFlat(refit.predict(rows))
    const fullTrain = toFlat(full.predict(rows))
    const surface = (scores: number[]) => grid.ys.map((_, i) => scores.slice(i * GRID, (i + 1) * GRID))
    return {
      rows,
      labels,
      kept,
      inSet,
      k: kept.length,
      errorsOutside: labels.filter((y, i) => !inSet.has(i) && refitTrain[i] !== y).length,
      errorsInside: labels.filter((y, i) => inSet.has(i) && fullTrain[i] !== y).length,
      fullTestError: fullTest.filter((v, i) => v !== testLabels[i]).length / TEST,
      refitTestError: refitTest.filter((v, i) => v !== testLabels[i]).length / TEST,
      disagreements: fullTest.filter((v, i) => v !== refitTest[i]).length,
      fullSurface: surface(toFlat(full.decisionFunction(grid.points))),
      refitSurface: surface(toFlat(refit.decisionFunction(grid.points))),
    }
  }, [noise, C, lengthscale, m, seed, grid])
  const build = useCallback(
    (fig: Figure) => {
      const inside = r.kept.map((i) => r.rows[i])
      const groups = [0, 1].map((g) => r.rows.filter((_, i) => !r.inSet.has(i) && r.labels[i] === g))
      return cartesian(
        [
          points(
            groups.flatMap((group, g) =>
              group.length > 0
                ? [
                    {
                      name: `moon ${g}`,
                      x: group.map((p) => p[0]),
                      y: group.map((p) => p[1]),
                      colour: g === 0 ? t.tab0 : t.tab1,
                      symbol: g === 0 ? 'circle' : 'rect',
                      size: 5,
                      opacity: 0.75,
                    },
                  ]
                : [],
            ),
          ),
          ...(inside.length > 0
            ? [
                points([
                  {
                    name: 'support vectors',
                    x: inside.map((p) => p[0]),
                    y: inside.map((p) => p[1]),
                    colour: t.fg,
                    symbol: 'diamond',
                    size: 12,
                  },
                ]),
              ]
            : []),
          contours(r.fullSurface, {
            x: grid.xs,
            y: grid.ys,
            levels: [0],
            colour: t.fg,
            width: 2,
            labels: false,
            name: 'boundary, all points',
          }),
          contours(r.refitSurface, {
            x: grid.xs,
            y: grid.ys,
            levels: [0],
            colour: t.tab2,
            width: 2,
            dash: 'dashed',
            labels: false,
            name: 'boundary, support vectors only',
          }),
        ],
        { figure: fig, aspect: 'equal', x: { label: 'x₁', limits: X_RANGE }, y: { label: 'x₂', limits: Y_RANGE } },
      )
    },
    [r, grid, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Support vectors as a compression set"
      purpose="The SVM refitted on its k support vectors alone draws the same boundary as the SVM fitted on all m points, and it classifies every point outside the support set correctly. The classifier is therefore described by k of the m examples, which is what a compression bound needs."
      controls={
        <>
          <NumberField
            label="input noise"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={0.4}
            step={0.01}
          />
          <NumberField
            label="SVM penalty C"
            value={C}
            onChange={(v) => set({ C: v })}
            min={0.01}
            max={1000}
            log
            ladder={[0.1, 1, 10, 100, 1000]}
            slider={false}
          />
          <NumberField
            label="RBF lengthscale"
            value={lengthscale}
            onChange={(v) => set({ lengthscale: v })}
            min={0.1}
            max={3}
            log
            ladder={[0.2, 0.5, 1, 2]}
            slider={false}
          />
          <NumberField
            label="training points m"
            value={m}
            onChange={(v) => set({ m: v })}
            min={20}
            max={600}
            integer
            ladder={[50, 200, 500]}
            slider={false}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={9999}
            integer
            slider={false}
          />
        </>
      }
      readouts={[
        { label: 'compression size k (support vectors)', value: `${r.k} of ${m}` },
        { label: 'errors outside the set (refit)', value: String(r.errorsOutside) },
        { label: 'training errors inside the set', value: String(r.errorsInside) },
        {
          label: 'test error: all points / support vectors only',
          value: `${fmt(r.fullTestError)} / ${fmt(r.refitTestError)}`,
        },
        { label: 'test points where the two disagree', value: `${r.disagreements} of ${TEST}` },
      ]}
      caption="A kernel SVM (aifn supportVectorMachine, Gaussian kernel) on two moons, fitted to all m training points and then refitted to its support vectors alone, the points with αᵢ > 0. The solid contour is the boundary f(x) = 0 of the full fit and the dashed contour that of the refit; they coincide. Support vectors are marked in ink. Every point outside the support set has αᵢ = 0 and margin at least 1, so the refit classifies it correctly, even when the classes overlap and some support vectors are training errors. The compression bound with k support vectors and no errors outside the set then applies. At the opening values k = 32 of m = 200, the test error is 0.035 for both fits, and the realisable compression bound with a union over k is (ln C(200, 32) + ln(200/0.05))/168 = 0.56. Lower the noise to 0.1: k falls to 13 and the bound to 0.29. Shorten the lengthscale to 0.1: the boundary wraps around individual points, k rises to 141 of 200, the test error to 0.072, and the bound passes 1. A classifier that needs most of its sample to describe it gets no guarantee from compression."
    >
      <ResponsiveChart aspect={1.45} narrowAspect={1.2} build={build} />
    </FigureFrame>
  )
}
