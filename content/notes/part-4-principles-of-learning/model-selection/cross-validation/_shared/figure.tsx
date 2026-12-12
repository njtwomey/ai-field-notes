/**
 * Small figure helpers shared by the cross-validation figures: the number format of their readouts, a settled copy
 * of a figure's inputs (heavy studies rerun once a control stops moving), a held axis range, grouped readouts and
 * the segments of an interval list as one broken curve.
 */
import { useEffect, useState } from 'react'
import { type Range, unionRange } from 'omai-render/figure'
import { Readouts, type ReadoutItem } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

/** Three significant figures, or a dash for a value that is not finite. */
export const fmt = (v: number | undefined) =>
  v !== undefined && Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—'

/**
 * The value as it was when it last stopped changing for `ms` milliseconds. A heavy study computed from the settled
 * inputs runs once a slider or a typed field comes to rest, not on every step; pass a memoised object so an unchanged
 * value keeps its identity.
 */
export function useSettled<T>(value: T, ms = 200): T {
  const [settled, setSettled] = useState(value)
  useEffect(() => {
    const id = setTimeout(() => setSettled(value), ms)
    return () => clearTimeout(id)
  }, [value, ms])
  return settled
}

/**
 * An axis range that only grows while `key` stays the same, and restarts from `fit` when it changes, so a curve
 * recomputed with other settings does not rescale the axis under the reader.
 */
export function useHeldRange(fit: Range, key: string): Range {
  const [held, setHeld] = useState<{ key: string; range: Range }>({ key, range: fit })
  const next = held.key === key ? (unionRange([held.range, fit]) ?? fit) : fit
  if (held.key !== key || next[0] !== held.range[0] || next[1] !== held.range[1]) setHeld({ key, range: next })
  return next
}

/**
 * The latest finished result of a job, held while a new run computes (draw it faded then); `undefined` until the first
 * run ends.
 */
export function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/** Readouts in titled groups, drawn under a figure's charts. */
export function ReadoutGroups({ groups }: { groups: readonly { title: string; items: readonly ReadoutItem[] }[] }) {
  return (
    <div className="flex flex-col gap-2">
      {groups.map((g) => (
        <div key={g.title}>
          <div className="mb-1 text-xs text-muted-foreground">{g.title}</div>
          <Readouts items={g.items} />
        </div>
      ))}
    </div>
  )
}

/** A segment from one point to another. */
export type Segment = { readonly from: readonly [number, number]; readonly to: readonly [number, number] }

/** Segments as the coordinates of one curve, broken between segments. */
export function segmentCurve(segs: readonly Segment[]): { x: number[]; y: number[] } {
  return {
    x: segs.flatMap((s) => [s.from[0], s.to[0], NaN]),
    y: segs.flatMap((s) => [s.from[1], s.to[1], NaN]),
  }
}
