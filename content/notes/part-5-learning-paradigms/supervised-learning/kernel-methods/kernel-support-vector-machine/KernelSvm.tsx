import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useColourMode,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { classificationData, decisionField, type Shape, SHAPES, WINDOW } from '../_shared/kernelSvm'

const N = 60
const RANGE: [number, number] = [-2, 2]

/** An RBF-kernel SVM: the decision function over the plane, its sign giving the class, and the support vectors. */
export function KernelSvm() {
  const t = useTokens()
  const mode = useColourMode()
  const { values, set } = useParams({ shape: 'circles' as Shape, noise: 0.1, ell: 0.5, C: 10, seed: 2 })
  const { ell, C, shape } = values

  const data = useMemo(
    () => classificationData(shape, N, values.noise, values.seed),
    [shape, values.noise, values.seed],
  )
  const r = useMemo(() => decisionField(data, C, ell, shape), [data, C, ell, shape])

  const surface = useMemo(
    () =>
      heatmap(
        r.field.map((row) => row.map((v) => Math.max(RANGE[0], Math.min(RANGE[1], v)))),
        {
          x: r.gx,
          y: r.gy,
          ramp: [...palette.diverging.negative, palette.diverging.midpoint[mode], ...palette.diverging.positive],
          range: RANGE,
          centre: 0,
          label: 'f(x)',
        },
      ),
    [r, mode],
  )

  const build = useCallback(
    (fig: Figure) => {
      const of = (c: number) => data.x.filter((_, i) => data.y[i] === c)
      const [neg, pos] = [of(0), of(1)]
      return cartesian(
        [
          surface,
          // The diamonds go under the class markers, so each support vector keeps its class colour inside the diamond.
          points([
            {
              name: 'support vectors',
              x: r.support.map((i) => data.x[i][0]),
              y: r.support.map((i) => data.x[i][1]),
              colour: t.fg,
              symbol: 'diamond',
              size: 15,
            },
          ]),
          points([
            { name: 'class −1', x: neg.map((p) => p[0]), y: neg.map((p) => p[1]), colour: t.tab0 },
            { name: 'class +1', x: pos.map((p) => p[0]), y: pos.map((p) => p[1]), colour: t.tab1, symbol: 'rect' },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'x₁', limits: WINDOW[shape].x },
          y: { label: 'x₂', limits: WINDOW[shape].y },
        },
      )
    },
    [surface, data, r.support, shape, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A kernel SVM with the Gaussian kernel"
      caption="The colour is the decision function $f(\xvec) = \sum_i \alpha_i y_i k(\xvec_i, \xvec) + b$, clipped to $[-2, 2]$: red where the SVM predicts class $+1$, blue for class $-1$, and the neutral band around the boundary $f = 0$. Diamonds mark the support vectors. A short length-scale $\ell$ lets every support vector carve its own island, and with a large $C$ the boundary wraps around individual points. A long length-scale makes the kernel nearly linear over the data and the boundary nearly straight, which cannot separate rings or XOR."
      controls={
        <>
          <Select label="data" value={shape} options={SHAPES} onChange={(v) => set({ shape: v })} />
          <NumberField
            label="noise"
            value={values.noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={0.4}
            step={0.01}
          />
          <NumberField
            label="kernel length-scale ℓ"
            value={values.ell}
            onChange={(v) => set({ ell: v })}
            min={0.05}
            max={4}
            log
            ladder={[0.1, 0.25, 0.5, 1, 2]}
          />
          <NumberField
            label="C"
            value={values.C}
            onChange={(v) => set({ C: v })}
            min={0.1}
            max={1000}
            log
            ladder={[0.1, 1, 10, 100, 1000]}
          />
          <NumberField
            label="data seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={100}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'support vectors', value: `${r.support.length} of ${N} (${r.atBound} at C)` },
        { label: 'training errors', value: String(r.trainErrors) },
      ]}
    >
      <div className="mx-auto w-full max-w-lg">
        <ResponsiveChart square build={build} />
      </div>
    </FigureFrame>
  )
}
