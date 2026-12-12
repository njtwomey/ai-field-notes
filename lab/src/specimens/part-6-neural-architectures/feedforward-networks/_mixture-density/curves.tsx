/** The training curves of the mixture density figures: NLL and squared error of both networks, with a step marker. */
import { useCallback } from 'react'
import { cartesian, lines, type Layer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, ResponsiveChart, useTokens } from 'omai-render/react'
import type { MdnRun } from './mdn-run'

type Tok = ReturnType<typeof useTokens>
const tab = (t: Tok, k: number) => [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k % 8]
/** A placeholder layer so an empty panel keeps its axes. */
const blank = (t: Tok, total: number): Layer => lines([{ x: [0, total], y: [1, 1], colour: t.grid, width: 0.5 }])

/** The NLL and MSE curves of both networks against the step, with the checkpoint's step as a draggable marker. */
export function TrainingCurves({
  run,
  step,
  onStep,
  steps,
}: {
  run: MdnRun | null
  step: number | undefined
  onStep: (step: number) => void
  /** The step count before a run exists. */
  steps: number
}) {
  const t = useTokens()
  const h = run?.history
  const total = run?.steps ?? steps
  const buildNll = useCallback(
    (fig: Figure) =>
      cartesian(
        h
          ? [
              lines([
                { name: 'MDN', x: h.step, y: h.nll, colour: tab(t, 1) },
                { name: 'squared error (Gaussian, residual σ)', x: h.step, y: h.meanNll, colour: tab(t, 0) },
              ]),
            ]
          : [blank(t, total)],
        {
          figure: fig,
          title: 'negative log-likelihood (training data)',
          x: { label: 'step', limits: [0, total] },
          y: { label: 'NLL per point' },
        },
      ),
    [h, total, t],
  )
  const buildMse = useCallback(
    (fig: Figure) =>
      cartesian(
        h
          ? [
              lines([
                { name: 'MDN mean', x: h.step, y: h.mse, colour: tab(t, 1) },
                { name: 'squared-error network', x: h.step, y: h.meanMse, colour: tab(t, 0) },
              ]),
            ]
          : [blank(t, total)],
        {
          figure: fig,
          title: 'squared error of E[y | x]',
          x: { label: 'step', limits: [0, total] },
          y: { label: 'squared error', scale: 'log' },
        },
      ),
    [h, total, t],
  )
  const marker =
    step !== undefined && run ? (
      <DraggableLine axis="x" value={step} onChange={onStep} min={0} max={run.steps} label={`step ${step}`} />
    ) : undefined
  return (
    <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
      <ResponsiveChart aspect={2} build={buildNll} overlay={marker} />
      <ResponsiveChart aspect={2} build={buildMse} overlay={marker} />
    </div>
  )
}
