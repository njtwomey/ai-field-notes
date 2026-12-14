import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { crossEntropy as discreteCrossEntropy } from 'omai-engine/information'
import { item, softmax, toFlat } from 'omai-engine/tensor'
import { MathText } from '@/components/content/MathText'
import { classAxis, classBars, useClassColors } from '../_shared/classColor'

type Distance = 'absolute' | 'squared'
const DISTANCES: { value: Distance; label: string }[] = [
  { value: 'absolute', label: '$|k - y|$' },
  { value: 'squared', label: '$(k - y)^2$' },
]

/** SORD target: softmax of −α φ(k, y) over the classes. */
function sord(k: number, y: number, alpha: number, distance: Distance): number[] {
  const logits = Array.from(
    { length: k },
    (_, c) => -alpha * (distance === 'absolute' ? Math.abs(c - y) : (c - y) ** 2),
  )
  return toFlat(softmax(logits))
}

/** Cross-entropy of a target against a confident prediction: 0.9 on class c, the rest spread evenly. */
function crossEntropy(target: number[], c: number): number {
  const k = target.length
  return item(
    discreteCrossEntropy(
      target,
      target.map((_, j) => (j === c ? 0.9 : 0.1 / (k - 1))),
    ),
  )
}

/** The top of a y range that starts at 0 and only grows, so the axis holds still as the controls move. */
function useHeldTop(peak: number): number {
  const [held, setHeld] = useState(peak)
  if (peak > held) setHeld(peak)
  return Math.max(held, peak)
}

/**
 * Soft ordinal labels (SORD): the target puts mass on neighbouring classes in proportion to exp(−α φ). The right panel
 * shows why this matters: against a one-hot target, cross-entropy charges every wrong class the same.
 */
export function SoftLabels() {
  const t = useTokens()
  const { values: state, set } = useParams({ k: 7, alpha: 1, distance: 'absolute' as Distance, y: 3 })
  const truth = Math.min(state.y, state.k) - 1
  const colors = useClassColors(state.k)

  const { target, left, right, meanDistance } = useMemo(() => {
    const target = sord(state.k, truth, state.alpha, state.distance)
    const oneHot = target.map((_, j) => (j === truth ? 1 : 0))
    const smooth = target.map((_, j) => (j === truth ? 0.9 : 0) + 0.1 / state.k)
    const classes = target.map((_, j) => j + 1)
    const left = { classes, target, smooth }
    const right = {
      classes,
      oneHot: classes.map((_, c) => crossEntropy(oneHot, c)),
      soft: classes.map((_, c) => crossEntropy(target, c)),
    }
    const meanDistance = target.reduce((s, p, j) => s + p * Math.abs(j - truth), 0)
    return { target, left, right, meanDistance }
  }, [state.k, truth, state.alpha, state.distance])

  const top = useHeldTop(Math.max(...right.oneHot, ...right.soft))

  const buildTarget = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          classBars(left.target, colors, 'SORD target'),
          lines([
            {
              name: 'uniform label smoothing ($\\epsilon = 0.1$)',
              x: left.classes,
              y: left.smooth,
              colour: t.tab1,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          x: classAxis('class $k$', state.k),
          y: { label: 'target probability', limits: [0, 1] },
        },
      ),
    [left, colors, state.k, t],
  )
  const buildCost = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'one-hot target', x: right.classes, y: right.oneHot, colour: t.tab2 },
            { name: 'SORD target', x: right.classes, y: right.soft, colour: t.tab0 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'predicted class $c$', limits: [1, state.k] },
          y: { label: 'cross-entropy', limits: [0, top * 1.05] },
        },
      ),
    [right, state.k, top, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Soft ordinal labels"
      caption={
        <MathText text="Left: the SORD target for the true class $y$, $t_k \propto \exp(-\alpha\,\phi(k, y))$ (bars), beside uniform label smoothing (dashed orange), which spreads its mass evenly whatever the distance. Right: the cross-entropy of the one-hot (green) and SORD (blue) targets against a confident prediction that puts 0.9 on class $c$. With a one-hot target every wrong $c$ costs the same; with the SORD target the cost grows with the distance from $y$. Larger $\alpha$ sharpens the target towards one-hot." />
      }
      controls={
        <>
          <NumberField
            label="classes $K$"
            integer
            value={state.k}
            onChange={(v) => set({ k: v })}
            min={3}
            max={10}
            step={1}
          />
          <NumberField
            label="sharpness $\alpha$"
            value={state.alpha}
            onChange={(v) => set({ alpha: v })}
            min={0.1}
            max={4}
            step={0.05}
          />
          <Choice
            label="distance $\phi$"
            value={state.distance}
            options={DISTANCES}
            onChange={(v) => set({ distance: v })}
          />
          <NumberField
            label="true class $y$ (at most $K$)"
            integer
            value={state.y}
            onChange={(v) => set({ y: v })}
            min={1}
            max={10}
          />
        </>
      }
      readouts={[
        { label: 'target mass on y', value: formatNumber(target[truth]) },
        { label: 'expected |k − y| under the target', value: formatNumber(meanDistance) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <div role="img" aria-label="Soft ordinal target distribution">
          <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={350 / 280} build={buildTarget} />
        </div>
        <div role="img" aria-label="Cross-entropy against a confident prediction">
          <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={350 / 280} build={buildCost} />
        </div>
      </div>
    </FigureFrame>
  )
}
