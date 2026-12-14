/**
 * Where to print the labels of points that crowd together (the weights or memberships of a few close neighbours): on a
 * ring about a centre, each at its point's angle, spread just enough that no two label boxes touch, the spread
 * centred on the points' own angles. A figure draws each label centred on its spot and joins it to its point.
 */

export type Spot = [number, number]

/**
 * The spots on a ring of `radius` about `centre` for labels of `width` by `height` (data units) belonging to the
 * points `at`.
 */
export function ringSpots(
  centre: readonly [number, number],
  at: readonly (readonly number[])[],
  radius: number,
  width: number,
  height: number,
): Spot[] {
  const angles = at.map((p) => Math.atan2(p[1] - centre[1], p[0] - centre[0]))
  const order = angles.map((_, i) => i).sort((a, b) => angles[a] - angles[b])
  // Along the ring a label needs its width where the ring runs across (top and bottom) and its height at the sides.
  const gap = (t: number) => (Math.abs(Math.sin(t)) * width + Math.abs(Math.cos(t)) * height) / radius
  const spread: number[] = []
  order.forEach((i, r) => {
    const previous = r === 0 ? -Infinity : spread[r - 1] + gap(angles[i])
    spread.push(Math.max(angles[i], previous))
  })
  const shift = order.reduce((s, i, r) => s + angles[i] - spread[r], 0) / Math.max(1, order.length)
  const spots: Spot[] = new Array(at.length)
  order.forEach((i, r) => {
    const t = spread[r] + shift
    spots[i] = [centre[0] + radius * Math.cos(t), centre[1] + radius * Math.sin(t)]
  })
  return spots
}
