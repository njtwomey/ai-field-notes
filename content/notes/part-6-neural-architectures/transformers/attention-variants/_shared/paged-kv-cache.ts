/**
 * The serving simulation of the note on paged attention: one seeded stream of requests served twice from the same pool
 * of KV-cache slots, once with contiguous allocation (each admitted request reserves its prompt plus the maximum output
 * length in one contiguous region, first fit) and once with paged allocation (fixed-size blocks handed out on demand
 * through a per-request block table, with blocks of a shared system prompt stored once). Every request decodes one token
 * per step. The block allocator stands in for a missing omai-engine function (`pagedKvCache`, see OMAI_ENGINE_GAPS.md);
 * the request stream is drawn with omai-engine's random functions.
 */
import { exponential, keyFromPath, randint } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

/** What a slot of the pool holds at a step. */
export const SLOT = { free: 0, reserved: 1, token: 2, shared: 3 } as const

/** One request: when it arrives, its prompt length and the number of tokens it will generate. */
export interface ServingRequest {
  readonly arrival: number
  readonly prompt: number
  readonly output: number
}

/** The input of {@link simulateServing}. */
export interface ServingInput {
  /** Slots in the pool (tokens of KV cache that fit in memory). */
  readonly capacity: number
  /** Tokens per block of the paged allocator. */
  readonly blockSize: number
  /** The longest output a request may produce; the contiguous allocator reserves it for every request. */
  readonly maxOutput: number
  readonly requests: number
  /** Mean steps between arrivals. */
  readonly meanGap: number
  /** Tokens of a system prompt that every request starts with (0 for none). */
  readonly sharedPrefix: number
  readonly seed: number
  /** Stop after this many steps whether or not every request is done. */
  readonly maxSteps?: number
}

/** One allocator's state after each step. */
export interface AllocatorTrace {
  /** Per step, the pool's slots (`SLOT` codes), row-major in address order. */
  readonly slots: Uint8Array[]
  /** Per step, the slots holding a token (a shared-prompt token once), and the slots allocated. */
  readonly stored: number[]
  readonly allocated: number[]
  /** Per step, requests decoding, waiting and finished. */
  readonly running: number[]
  readonly waiting: number[]
  readonly finished: number[]
  /** Per step, preemptions so far (paged only: a request evicted when no block is free, recomputed later). */
  readonly preempted: number[]
  /** The step at which the last request finished, or undefined if it did not within the step limit. */
  readonly done?: number
}

/** The simulation: the request stream and the two allocators' traces over the same steps. */
export interface ServingTrace {
  readonly input: ServingInput
  readonly requests: readonly ServingRequest[]
  readonly contiguous: AllocatorTrace
  readonly paged: AllocatorTrace
  readonly steps: number
}

/** A seeded stream of requests: exponential gaps, uniform prompts, exponential outputs capped at the maximum. */
export function requestStream(input: ServingInput): ServingRequest[] {
  const n = Math.max(1, Math.round(input.requests))
  const gaps = toFlat(exponential(keyFromPath(input.seed, 0), [n], 1 / Math.max(0.1, input.meanGap)))
  const prompts = toFlat(randint(keyFromPath(input.seed, 1), [n], 16, 161))
  const outputs = toFlat(exponential(keyFromPath(input.seed, 2), [n], 1 / Math.max(1, input.maxOutput / 3)))
  let t = 0
  return gaps.map((g, i) => {
    if (i > 0) t += Math.round(g)
    return {
      arrival: t,
      prompt: Math.max(1, Math.round(prompts[i] ?? 16) + Math.max(0, input.sharedPrefix)),
      output: Math.min(input.maxOutput, Math.max(1, Math.ceil(outputs[i] ?? 1))),
    }
  })
}

interface Live {
  readonly id: number
  /** Tokens to process at admission: the prompt, plus any tokens generated before a preemption. */
  context: number
  generated: number
  admitted: number
}

/** A trace builder shared by the two allocators. */
function recorder() {
  const trace = {
    slots: [] as Uint8Array[],
    stored: [] as number[],
    allocated: [] as number[],
    running: [] as number[],
    waiting: [] as number[],
    finished: [] as number[],
    preempted: [] as number[],
  }
  return trace
}

/** Contiguous allocation: a region of prompt + maximum output per request, first fit, admitted in arrival order. */
function contiguous(input: ServingInput, requests: readonly ServingRequest[], steps: number): AllocatorTrace {
  const cap = input.capacity
  const trace = recorder()
  const owner = new Int32Array(cap).fill(-1)
  const regions = new Map<number, { start: number; size: number }>()
  const running: Live[] = []
  const waiting: number[] = []
  let next = 0
  let finished = 0
  let done: number | undefined
  const firstFit = (size: number): number => {
    let run = 0
    for (let s = 0; s < cap; s++) {
      run = owner[s] === -1 ? run + 1 : 0
      if (run === size) return s - size + 1
    }
    return -1
  }
  for (let step = 0; step < steps; step++) {
    while (next < requests.length && (requests[next]?.arrival ?? Infinity) <= step) waiting.push(next++)
    while (waiting.length > 0) {
      const id = waiting[0] ?? 0
      const r = requests[id]
      if (r === undefined) break
      const size = Math.min(cap, r.prompt + input.maxOutput)
      const start = firstFit(size)
      if (start < 0) break
      waiting.shift()
      owner.fill(id, start, start + size)
      regions.set(id, { start, size })
      running.push({ id, context: r.prompt, generated: 0, admitted: step })
    }
    for (const live of running) live.generated++
    const slots = new Uint8Array(cap)
    let stored = 0
    let allocated = 0
    for (const live of running) {
      const reg = regions.get(live.id)
      if (reg === undefined) continue
      const used = Math.min(reg.size, live.context + live.generated)
      slots.fill(SLOT.reserved, reg.start, reg.start + reg.size)
      slots.fill(SLOT.token, reg.start, reg.start + used)
      stored += used
      allocated += reg.size
    }
    trace.slots.push(slots)
    trace.stored.push(stored)
    trace.allocated.push(allocated)
    for (let i = running.length - 1; i >= 0; i--) {
      const live = running[i]
      if (live === undefined || live.generated < (requests[live.id]?.output ?? 0)) continue
      const reg = regions.get(live.id)
      if (reg !== undefined) owner.fill(-1, reg.start, reg.start + reg.size)
      regions.delete(live.id)
      running.splice(i, 1)
      finished++
    }
    trace.running.push(running.length)
    trace.waiting.push(waiting.length + requests.length - next)
    trace.finished.push(finished)
    trace.preempted.push(0)
    if (done === undefined && finished === requests.length) done = step
  }
  return done === undefined ? trace : { ...trace, done }
}

/**
 * Paged allocation: blocks of `blockSize` slots handed out when a request's last block is full, listed in its block
 * table; the full blocks of the shared system prompt are stored once and counted by reference. When a request needs a
 * block and none is free, the most recently admitted request is preempted: its blocks are freed and it waits at the
 * head of the queue, to be recomputed from its prompt and the tokens it had generated.
 */
function paged(input: ServingInput, requests: readonly ServingRequest[], steps: number): AllocatorTrace {
  const bs = Math.max(1, Math.round(input.blockSize))
  const nBlocks = Math.floor(input.capacity / bs)
  const trace = recorder()
  const free: number[] = Array.from({ length: nBlocks }, (_, b) => b)
  const sharedBlocks = Math.floor(Math.max(0, input.sharedPrefix) / bs)
  let prefix: number[] = []
  const tables = new Map<number, number[]>()
  const running: Live[] = []
  const waiting: number[] = []
  const carried = new Map<number, number>()
  let next = 0
  let finished = 0
  let preempted = 0
  let done: number | undefined
  const take = (): number | undefined => free.shift()
  const release = (blocks: readonly number[]) => {
    free.push(...blocks)
    free.sort((a, b) => a - b)
  }
  const ownTokens = (live: Live) => live.context + live.generated - sharedBlocks * bs
  const releasePrefixIfUnused = () => {
    if (running.length === 0 && prefix.length > 0) {
      release(prefix)
      prefix = []
    }
  }
  /** Preempt the most recently admitted request; returns it, or undefined when nothing runs. */
  const preemptLatest = (): Live | undefined => {
    let latest = -1
    running.forEach((l, i) => {
      if (latest < 0 || l.admitted >= (running[latest]?.admitted ?? 0)) latest = i
    })
    const victim = running[latest]
    if (victim === undefined) return undefined
    running.splice(latest, 1)
    release(tables.get(victim.id) ?? [])
    tables.delete(victim.id)
    carried.set(victim.id, victim.generated)
    waiting.unshift(victim.id)
    preempted++
    releasePrefixIfUnused()
    return victim
  }
  for (let step = 0; step < steps; step++) {
    while (next < requests.length && (requests[next]?.arrival ?? Infinity) <= step) waiting.push(next++)
    while (waiting.length > 0) {
      const id = waiting[0] ?? 0
      const r = requests[id]
      if (r === undefined) break
      const before = carried.get(id) ?? 0
      const context = r.prompt + before
      const needPrefix = prefix.length === 0 ? sharedBlocks : 0
      const needOwn = Math.ceil((context - sharedBlocks * bs) / bs)
      if (free.length < needPrefix + needOwn) break
      waiting.shift()
      if (needPrefix > 0) prefix = Array.from({ length: needPrefix }, () => take() ?? 0)
      tables.set(
        id,
        Array.from({ length: needOwn }, () => take() ?? 0),
      )
      running.push({ id, context: r.prompt, generated: before, admitted: step })
      carried.delete(id)
    }
    // Each running request writes one token; a request whose last block is full first needs a new one.
    for (const live of [...running]) {
      if (!running.includes(live)) continue
      const table = tables.get(live.id) ?? []
      if (ownTokens(live) + 1 > table.length * bs) {
        let block = take()
        while (block === undefined) {
          const victim = preemptLatest()
          if (victim === undefined || victim === live) break
          block = take()
        }
        if (!running.includes(live) || block === undefined) continue
        table.push(block)
        tables.set(live.id, table)
      }
      live.generated++
    }
    const slots = new Uint8Array(nBlocks * bs)
    let stored = prefix.length > 0 ? sharedBlocks * bs : 0
    let allocated = prefix.length * bs
    for (const b of prefix) slots.fill(SLOT.shared, b * bs, (b + 1) * bs)
    for (const live of running) {
      const table = tables.get(live.id) ?? []
      const own = Math.max(0, ownTokens(live))
      table.forEach((b, j) => {
        const used = Math.max(0, Math.min(bs, own - j * bs))
        slots.fill(SLOT.reserved, b * bs, (b + 1) * bs)
        slots.fill(SLOT.token, b * bs, b * bs + used)
        stored += used
      })
      allocated += table.length * bs
    }
    trace.slots.push(slots)
    trace.stored.push(stored)
    trace.allocated.push(allocated)
    for (let i = running.length - 1; i >= 0; i--) {
      const live = running[i]
      if (live === undefined || live.generated < (requests[live.id]?.output ?? 0)) continue
      release(tables.get(live.id) ?? [])
      tables.delete(live.id)
      running.splice(i, 1)
      finished++
    }
    releasePrefixIfUnused()
    trace.running.push(running.length)
    trace.waiting.push(waiting.length + requests.length - next)
    trace.finished.push(finished)
    trace.preempted.push(preempted)
    if (done === undefined && finished === requests.length) done = step
  }
  return done === undefined ? trace : { ...trace, done }
}

/** Serve the same request stream with both allocators, step by step. */
export function simulateServing(input: ServingInput): ServingTrace {
  const requests = requestStream(input)
  const limit = Math.max(1, Math.round(input.maxSteps ?? 1500))
  const probe = contiguous(input, requests, limit)
  const steps = Math.min(limit, (probe.done ?? limit - 1) + 1)
  return {
    input,
    requests,
    contiguous: trim(probe, steps),
    paged: paged(input, requests, steps),
    steps,
  }
}

function trim(t: AllocatorTrace, n: number): AllocatorTrace {
  const out = {
    slots: t.slots.slice(0, n),
    stored: t.stored.slice(0, n),
    allocated: t.allocated.slice(0, n),
    running: t.running.slice(0, n),
    waiting: t.waiting.slice(0, n),
    finished: t.finished.slice(0, n),
    preempted: t.preempted.slice(0, n),
  }
  return t.done === undefined ? out : { ...out, done: t.done }
}
