import { useCallback, useMemo } from 'react'
import { linearRecurrence } from 'omai-engine/nn'
import { Generator } from 'omai-engine/random'
import { div, einsum, expandDims, norm, square, sub, sum, toArray, type Value } from 'omai-engine/tensor'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { deltaRuleStates } from '../../_shared/delta-rule'

/**
 * Write T = 3d random pairs (unit keys k_s in R^d, values v_s in R^d) into a d × d memory, one per step, and after each
 * write read back every pair stored so far. err[t][s] = ‖S_t k_s − v_s‖² / ‖v_s‖² for s ≤ t.
 */
function recall(d: number, beta: number, alpha: number) {
  const T = 3 * d
  const s = new Generator(11)
  const raw = s.normal([T, d])
  const k = div(raw, norm(raw, 2, -1, true))
  const v = s.normal([T, d])
  const delta = deltaRuleStates(toArray(k) as number[][], toArray(v) as number[][], beta, alpha)
  const additive = linearRecurrence([[[alpha]]], einsum('tv,tk->tvk', v, k))
  const vv = sum(square(v), -1)
  const errors = (states: Value) => {
    const reads = einsum('tvk,sk->tsv', states, k)
    return toArray(div(sum(square(sub(reads, expandDims(v, 0))), -1), expandDims(vv, 0))) as number[][]
  }
  return { T, delta: errors(delta), additive: errors(additive) }
}

const meanStored = (err: number[][]) => err.map((row, t) => row.slice(0, t + 1).reduce((a, b) => a + b, 0) / (t + 1))

/** Retrieval error of the additive (linear attention) and delta-rule memories as pairs are written. */
export function AssociativeRecall() {
  const t = useTokens()
  const { values: state, set } = useParams({ d: 16, beta: 1, alpha: 1, N: 24 })
  const { d, beta, alpha } = state
  const r = useMemo(() => recall(d, beta, alpha), [d, beta, alpha])
  const N = Math.max(1, Math.min(Math.round(state.N), r.T))

  const written = useMemo(() => Array.from({ length: r.T }, (_, i) => i + 1), [r.T])
  const meanDelta = useMemo(() => meanStored(r.delta), [r.delta])
  const meanAdditive = useMemo(() => meanStored(r.additive), [r.additive])
  const pairs = written.slice(0, N)
  const top = Math.max(...meanAdditive, ...meanDelta)

  const buildTop = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'additive (linear attention)', x: written, y: meanAdditive, colour: t.tab0 },
            { name: 'delta rule', x: written, y: meanDelta, colour: t.tab1 },
            { name: '$N = d$', x: [d, d], y: [0, top], colour: t.muted, dash: 'dashed', width: 1 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'pairs written $N$', limits: [1, r.T] },
          y: { label: 'mean relative error, stored pairs' },
        },
      ),
    [written, meanAdditive, meanDelta, d, top, r.T, t],
  )
  const buildBottom = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'additive (linear attention)',
              x: pairs,
              y: r.additive[N - 1].slice(0, N),
              colour: t.tab0,
              markers: true,
            },
            { name: 'delta rule', x: pairs, y: r.delta[N - 1].slice(0, N), colour: t.tab1, markers: true },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'pair $s$ (1 = oldest), after $N$ writes', limits: [0.5, r.T + 0.5] },
          y: { label: 'relative error of pair $s$' },
        },
      ),
    [pairs, r, N, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Associative recall: additive and delta-rule memories"
      controls={
        <>
          <NumberField
            label="key and value dimension $d$"
            value={d}
            onChange={(v) => set({ d: v })}
            min={2}
            max={32}
            integer
            ladder={[4, 8, 16, 32]}
          />
          <NumberField
            label="writing strength $\beta$"
            value={beta}
            onChange={(v) => set({ beta: v })}
            min={0.01}
            max={1.99}
            ladder={[0.25, 0.5, 1, 1.5]}
          />
          <NumberField
            label="decay $\alpha$ (1 = no decay)"
            value={alpha}
            onChange={(v) => set({ alpha: v })}
            min={0.01}
            max={1}
            ladder={[0.9, 0.95, 0.99, 1]}
          />
        </>
      }
      caption="A $d \times d$ memory receives one random pair (unit key, value) per step. After each write, every pair stored so far is read back by its key. Top: the mean relative error $\lVert S k_s - v_s \rVert^2 / \lVert v_s \rVert^2$ over the stored pairs against the number written. The additive memory of linear attention adds every pair, so each read also returns the other values weighted by their keys' overlaps, and the error grows with $N$ from the second write. The delta rule first subtracts what the memory already returns for the key, so with $\beta = 1$ the newest pair is stored exactly and older pairs change only along the new key. Past $N = d$ no $d \times d$ memory can hold every pair; the delta rule then keeps the recent ones and gives up the oldest. Bottom: the error of each pair after $N$ writes, oldest first. Drag $N$ on the top panel. A $\beta$ below 1 stores each pair only partly and disturbs the old ones less; $\alpha$ below 1 adds Gated DeltaNet's decay."
      readouts={[
        { label: 'pairs written $N$', value: String(N) },
        { label: 'mean error, additive', value: formatNumber(meanAdditive[N - 1]) },
        { label: 'mean error, delta rule', value: formatNumber(meanDelta[N - 1]) },
        { label: 'newest pair, delta rule', value: formatNumber(r.delta[N - 1][N - 1]) },
        { label: 'memory size', value: `${d} × ${d} = ${d * d} numbers` },
      ]}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 220}
          narrowAspect={720 / 320}
          build={buildTop}
          overlay={
            <DraggableLine
              colour={t.tab2}
              axis="x"
              value={N}
              min={1}
              max={r.T}
              step={1}
              label="N"
              onChange={(x) => set({ N: Math.round(Math.min(r.T, Math.max(1, x))) })}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={720 / 220} narrowAspect={720 / 320} build={buildBottom} />
      </div>
    </FigureFrame>
  )
}
