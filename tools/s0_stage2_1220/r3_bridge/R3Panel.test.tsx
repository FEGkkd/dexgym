// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { R3Panel } from './R3Panel'

const snapshot = {
  online: true, mode: 'replay', updated_ms: 5,
  calibration: { id: 'cal-42', accepted: false },
  camera: { points: 1024, hz: 15, depth_age_ms: 23 },
  joints: { arm_count: 7, hand_count: 20 },
  policy: { step: 1, total: 944, inference_ms: 17.5, cmd_count: 0 },
  cloud: Array.from({ length: 1024 }, (_, i) => [i * 0.001, 0, 0, 1, 0.5, 0]),
}

const get = vi.fn<typeof fetch>()
function reply(data: unknown, type = 'application/json; charset=utf-8') {
  return new Response(JSON.stringify(data), { headers: { 'Content-Type': type } })
}
async function start() {
  render(<R3Panel />)
  await act(async () => { fireEvent.click(screen.getByRole('button', { name: '开始查看' })) })
}
async function tick(ms: number) {
  await act(async () => { await vi.advanceTimersByTimeAsync(ms) })
}

describe('R3Panel', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    vi.stubGlobal('fetch', get.mockReset())
  })
  afterEach(() => {
    cleanup()
    vi.useRealTimers()
    vi.unstubAllGlobals()
  })

  it('waits for a click, polls only the same-origin GET and aborts when stopped', async () => {
    get.mockResolvedValueOnce(reply(snapshot)).mockImplementation(() => new Promise(() => {}))
    render(<R3Panel />)
    expect(screen.getByText('禁写动作')).toBeTruthy()
    await tick(3000)
    expect(get).not.toHaveBeenCalled()
    await act(async () => { fireEvent.click(screen.getByRole('button', { name: '开始查看' })) })
    expect(screen.getByText('回放数据（非实机）')).toBeTruthy()
    expect(screen.queryByText('实机数据')).toBeNull()
    expect(screen.getByText(/cal-42.*未验收/)).toBeTruthy()
    const dots = screen.getByRole('img').querySelectorAll('circle')
    expect(dots.length).toBe(1024)
    expect(dots[0].getAttribute('fill')).toBe('rgb(255,128,0)')
    expect(Number(dots[0].getAttribute('cx'))).toBeLessThan(Number(dots[1023].getAttribute('cx')))
    await tick(999)
    expect(get).toHaveBeenCalledTimes(1)
    await tick(1)
    expect(get).toHaveBeenCalledTimes(2)
    for (const [url, init] of get.mock.calls) {
      expect(url).toBe('/api/sim2real/r3/status')
      expect(init).toMatchObject({ method: 'GET', mode: 'same-origin', redirect: 'error', cache: 'no-store' })
    }
    fireEvent.click(screen.getByRole('button', { name: '停止查看' }))
    expect(get.mock.calls[1][1]?.signal?.aborted).toBe(true)
    expect(screen.queryByRole('img')).toBeNull()
    await tick(5000)
    expect(get).toHaveBeenCalledTimes(2)
  })

  it('expires readings even while waiting for the following response', async () => {
    get.mockResolvedValueOnce(reply({ ...snapshot, mode: 'live' }))
      .mockImplementation(() => new Promise(() => {}))
    await start()
    expect(screen.getByText('实机数据')).toBeTruthy()
    await tick(2000)
    expect(screen.getByText(/快照已过期/)).toBeTruthy()
    expect(screen.queryByRole('img')).toBeNull()
    expect(screen.queryByText(/cal-42/)).toBeNull()
    cleanup()
    expect(get.mock.calls[1][1]?.signal?.aborted).toBe(true)
  })

  it('clears old data on offline, invalid, stale and failed responses and recovers', async () => {
    get.mockResolvedValueOnce(reply(snapshot))
      .mockResolvedValueOnce(reply({ ...snapshot, online: false, blocked: ['没有快照'] }))
      .mockResolvedValueOnce(reply({ ...snapshot, updated_ms: 2500 }))
      .mockResolvedValueOnce(reply({ ...snapshot, updated_ms: null }))
      .mockResolvedValueOnce(reply(snapshot, 'text/html'))
      .mockResolvedValueOnce(new Response('{', { headers: { 'Content-Type': 'application/json' } }))
      .mockResolvedValueOnce(new Response(null, { status: 503 }))
      .mockRejectedValueOnce(new Error('offline'))
      .mockResolvedValueOnce(reply({ ...snapshot, cloud: null, policy: null }))
    await start()
    for (const pattern of [/离线.*没有快照/, /已过期/, /无法确认/, /格式异常/, /格式异常/, /HTTP 503/, /无法读取/]) {
      await tick(1000)
      expect(screen.getByText(pattern)).toBeTruthy()
      expect(screen.queryByRole('img')).toBeNull()
      expect(screen.queryByText(/cal-42/)).toBeNull()
    }
    await tick(1000)
    expect(screen.getByText('快照未附点云')).toBeTruthy()
    expect(screen.getByText(/指令数 —/)).toBeTruthy()
  })

  it('does not infer readiness from partial data, and flags reported commands', async () => {
    get.mockResolvedValueOnce(reply({
      online: true, mode: 'replay', updated_ms: 0, blocked: ['等待标定'],
      cloud: [[1, 2]], policy: { cmd_count: 2 },
    }))
    await start()
    expect(screen.getByText(/等待标定/)).toBeTruthy()
    expect(screen.getByText(/待确认/)).toBeTruthy()
    expect(screen.getByRole('alert').textContent).toContain('指令数为 2')
    expect(screen.getByText(/点云格式异常/)).toBeTruthy()
    expect(screen.queryByRole('img')).toBeNull()
  })
})
