import { useCallback, useMemo } from 'react'
import { band, cartesian, lines, points, type Layer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  SeedInput,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import {
  type Curve,
  type Family,
  FAMILIES,
  farShift,
  fitFamily,
  GRID,
  sample,
  trueMean,
  X_RANGE,
} from '../_shared/model-families'

const Y_LIMITS: [number, number] = [-2.5, 2.5]
const HANDLE_Y: [number, number] = [-2.4, 2.4]
const TRUTH_Y = GRID.map(trueMean)
/** Curves are drawn clipped just outside the axis limits; a high-degree polynomial on few points swings far beyond them. */
const clip = (ys: readonly number[]) => ys.map((v) => Math.max(-3, Math.min(3, v)))

const TITLES: Record<Family, string> = {
  parametric: 'parametric: polynomial least squares',
  kernel: 'kernel: kernel ridge regression',
  tree: 'tree: CART regression tree',
  probabilistic: 'probabilistic: Gaussian process',
}

/**
 * The same sample fitted by four model families, with one extra point that can be dragged. Each panel draws the fit
 * with the point (solid) and without it (dashed), so the reach of one point's pull shows the family's assumptions.
 */
export function ModelFamilies() {
  const t = useTokens()
  const { values, set } = useParams({ n: 30, seed: 3, degree: 5, lengthScale: 0.1, depth: 3, px: 0.75, py: 1 })
  const { n, seed, degree, lengthScale, depth, px, py } = values
  const knobs = useMemo(() => ({ degree, lengthScale, depth }), [degree, lengthScale, depth])

  const data = useMemo(() => sample(seed, n), [seed, n])
  const without = useMemo(
    () => Object.fromEntries(FAMILIES.map((f) => [f, fitFamily(f, data.x, data.y, knobs)])) as Record<Family, Curve>,
    [data, knobs],
  )
  const withPoint = useMemo(() => {
    const x = [...data.x, px]
    const y = [...data.y, py]
    return Object.fromEntries(FAMILIES.map((f) => [f, fitFamily(f, x, y, knobs)])) as Record<Family, Curve>
  }, [data, knobs, px, py])
  const colours = useMemo<Record<Family, string>>(
    () => ({ parametric: t.tab0, kernel: t.tab1, tree: t.tab2, probabilistic: t.tab3 }),
    [t],
  )

  const buildFor = useCallback(
    (family: Family) => (fig: Figure) => {
      const colour = colours[family]
      const fit = withPoint[family]
      const layers: Layer[] = []
      if (fit.lower && fit.upper) {
        layers.push(
          band([
            {
              name: '95% predictive band',
              x: GRID,
              lower: clip(fit.lower),
              upper: clip(fit.upper),
              colour,
              opacity: 0.16,
            },
          ]),
        )
      }
      layers.push(
        lines([
          { name: 'true mean $\\sin(2\\pi x)$', x: GRID, y: TRUTH_Y, colour: t.muted, dash: 'dashed', width: 1 },
          {
            name: 'fit without the movable point',
            x: GRID,
            y: clip(without[family].y),
            colour,
            dash: 'dashed',
            width: 1.5,
            opacity: 0.7,
          },
          { name: 'fit with it', x: GRID, y: clip(fit.y), colour, width: 2.5 },
        ]),
        points([
          { name: 'sample', x: data.x, y: data.y, colour: t.fg, size: 4 },
          { name: 'movable point', x: [px], y: [py], colour: t.fg, size: 9, symbol: 'diamond' },
        ]),
      )
      return cartesian(layers, {
        figure: fig,
        title: TITLES[family],
        legend: false,
        x: { label: '$x$', limits: X_RANGE },
        y: { label: '$y$', limits: Y_LIMITS },
      })
    },
    [withPoint, without, data, px, py, colours, t],
  )
  const builds = useMemo(
    () => Object.fromEntries(FAMILIES.map((f) => [f, buildFor(f)])) as Record<Family, ReturnType<typeof buildFor>>,
    [buildFor],
  )

  const reach = (f: Family) => formatNumber(farShift(without[f].y, withPoint[f].y, px))
  const snap = (v: number) => Math.round(v * 100) / 100

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="One sample, four model families"
      caption={`Thirty points from omai's curve generator around $\\sin(2\\pi x)$ (dashed grey) with noise standard deviation 0.25, plus one movable point (the pink circle, the drag handle, draggable in every panel). Each panel fits one family with an omai estimator: a degree-5 polynomial by least squares (linearModel), kernel ridge regression with a Gaussian kernel of length scale 0.1 and penalty 0.1 (kernelRidge), a CART regression tree of depth 3 (decisionTreeRegressor), and a Gaussian process whose length scale, output scale and noise level maximise the marginal likelihood (gpRegression), drawn with its 95% predictive band. The solid curve is the fit with the movable point, the dashed one without it. At the start the movable point sits 2 above the true curve at $x = 0.75$. The polynomial moves by up to 0.83 at points more than 0.25 away from it, the kernel fit by 0.03 and the tree by 0, because only the leaf that holds the point changes. The Gaussian process mean moves by 0.10 there, but its fitted noise standard deviation rises from 0.23 to 0.45, so its band widens from about 1.0 to 1.9 everywhere: the probabilistic model reports the outlier as extra noise.`}
      controls={
        <>
          <NumberField
            label="training points $n$"
            value={n}
            onChange={(v) => set({ n: v })}
            min={8}
            max={80}
            integer
            ladder={[10, 30, 80]}
          />
          <NumberField
            label="polynomial degree"
            value={degree}
            onChange={(v) => set({ degree: v })}
            min={1}
            max={12}
            integer
            ladder={[1, 3, 5, 9, 12]}
          />
          <NumberField
            label="kernel length scale $\ell$"
            value={lengthScale}
            onChange={(v) => set({ lengthScale: v })}
            min={0.02}
            max={0.5}
            log
            ladder={[0.03, 0.1, 0.3]}
          />
          <NumberField
            label="tree depth"
            value={depth}
            onChange={(v) => set({ depth: v })}
            min={1}
            max={8}
            integer
            ladder={[1, 3, 6]}
          />
          <SeedInput value={seed} onChange={(v) => set({ seed: v })} />
        </>
      }
      readouts={[
        { label: 'largest shift beyond 0.25 of the point: polynomial', value: reach('parametric') },
        { label: 'kernel ridge', value: reach('kernel') },
        { label: 'tree', value: reach('tree') },
        { label: 'Gaussian process mean', value: reach('probabilistic') },
        {
          label: 'GP noise sd without / with the point',
          value: `${formatNumber(without.probabilistic.noiseSd ?? NaN)} / ${formatNumber(withPoint.probabilistic.noiseSd ?? NaN)}`,
        },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        {FAMILIES.map((family) => (
          <ResponsiveChart
            key={family}
            aspect={360 / 260}
            build={builds[family]}
            overlay={
              <DraggablePoints
                points={[[px, py]]}
                constrain={inBox(X_RANGE, HANDLE_Y)}
                onChange={(pts) => {
                  const p = pts[0]
                  if (p) set({ px: snap(p[0]), py: snap(p[1]) })
                }}
                colour={t.tab4}
                labels={['movable point']}
              />
            }
          />
        ))}
      </div>
    </FigureFrame>
  )
}
