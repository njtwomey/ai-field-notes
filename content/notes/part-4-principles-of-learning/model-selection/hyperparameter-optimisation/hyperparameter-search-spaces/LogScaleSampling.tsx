import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { keyFromPath } from 'omai-engine/random'
import { dict, real, sample } from 'omai-engine/space'
import { linspace, toFlat } from 'omai-engine/tensor'
import { svmError } from '../_shared/svmSurface'

const LOG_SPACE = dict({ C: real(0.01, 1000, { log: true }) })
const LINEAR_SPACE = dict({ C: real(0.01, 1000) })
const LOG_C = toFlat(linspace(-2, 3, 201))

/**
 * The same number of random trials of the SVM penalty C, drawn uniformly on a log scale and on a linear scale, over
 * the cross-validated error at one kernel width γ.
 */
export function LogScaleSampling() {
  const t = useTokens()
  const { values, set } = useParams({ trials: 20, logGamma: -2, seed: 1 })
  const { trials, logGamma, seed } = values

  const curve = useMemo(
    () => ({ x: LOG_C.map((v) => 10 ** v), y: LOG_C.map((v) => svmError(v, logGamma)) }),
    [logGamma],
  )
  const draws = useMemo(() => {
    const draw = (name: string, sp: typeof LOG_SPACE | typeof LINEAR_SPACE) =>
      Array.from(
        { length: trials },
        (_, k) => (sample(sp, keyFromPath(0, `log-scale-sampling/${seed}`, name, k)) as { C: number }).C,
      )
    return { log: draw('log', LOG_SPACE), linear: draw('linear', LINEAR_SPACE) }
  }, [trials, seed])

  const errors = (cs: number[]) => cs.map((c) => svmError(Math.log10(c), logGamma))
  const logErrors = errors(draws.log)
  const linearErrors = errors(draws.linear)
  const below = (cs: number[]) => cs.filter((c) => c < 10).length

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'error at this γ', x: curve.x, y: curve.y, colour: t.muted, width: 1, opacity: 0.7 }]),
          points([
            { name: 'log-uniform trials', x: draws.log, y: logErrors, colour: t.tab1 },
            { name: 'uniform trials', x: draws.linear, y: linearErrors, colour: t.tab2 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'penalty C', scale: 'log', limits: [0.01, 1000] },
          y: { label: 'cross-validated error' },
        },
      ),
    [curve, draws, logErrors, linearErrors, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Random trials of C on a log scale and on a linear scale"
      caption="The cross-validated error of an RBF support vector machine against its penalty C, at the kernel width set by the slider, on a log axis. Orange points: N trials with log C drawn uniformly, so each of the five decades gets a fifth of them. Green points: N trials with C drawn uniformly on [0.01, 1000], which puts 90% of them in the top decade. At the default width the lowest error is at C = 10, and the linear-scale trials rarely reach below it. Move the width to shift the optimum, and change the seed for a new draw."
      controls={
        <>
          <NumberField
            label="trials N"
            value={trials}
            onChange={(v) => set({ trials: v })}
            min={1}
            max={200}
            integer
            slider={false}
            ladder={[5, 10, 20, 50, 100]}
          />
          <NumberField
            label="kernel width log₁₀ γ"
            value={logGamma}
            onChange={(v) => set({ logGamma: v })}
            min={-3}
            max={2}
            step={0.25}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            integer
            slider={false}
          />
        </>
      }
      readouts={[
        { label: 'trials with C < 10, log scale', value: String(below(draws.log)) },
        { label: 'trials with C < 10, linear scale', value: String(below(draws.linear)) },
        { label: 'best error, log scale', value: formatNumber(Math.min(...logErrors)) },
        { label: 'best error, linear scale', value: formatNumber(Math.min(...linearErrors)) },
        { label: 'lowest error at this γ', value: formatNumber(Math.min(...curve.y)) },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
