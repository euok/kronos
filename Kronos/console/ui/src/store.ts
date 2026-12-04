import { create } from 'zustand'
import { createJSONStorage, persist } from 'zustand/middleware'

type Theme = 'dark' | 'light'
export type ConsoleAlert = {
  id: string
  kind: 'kill_switch' | 'reconciliation' | 'stale_data' | 'run_failure' | 'limit_near' | 'audit'
  message: string
  createdAt: string
}

type ConsoleState = {
  token: string | null
  csrfToken: string | null
  theme: Theme
  alerts: ConsoleAlert[]
  setAuth: (token: string, csrfToken: string) => void
  clearAuth: () => void
  setTheme: (theme: Theme) => void
  addAlert: (kind: ConsoleAlert['kind'], message: string, id?: string) => void
  dismissAlert: (id: string) => void
}

export const useConsoleStore = create<ConsoleState>()(persist((set) => ({
  token: null,
  csrfToken: null,
  theme: 'dark',
  alerts: [],
  setAuth: (token, csrfToken) => set({ token, csrfToken }),
  clearAuth: () => set({ token: null, csrfToken: null }),
  setTheme: (theme) => set({ theme }),
  addAlert: (kind, message, id = `${kind}-${Date.now()}`) => set((state) => ({
    alerts: state.alerts.some((alert) => alert.id === id)
      ? state.alerts
      : [{ id, kind, message, createdAt: new Date().toISOString() }, ...state.alerts].slice(0, 100),
  })),
  dismissAlert: (id) => set((state) => ({
    alerts: state.alerts.filter((alert) => alert.id !== id),
  })),
}), {
  name: 'kronos-console-ui-state',
  storage: createJSONStorage(() => localStorage),
  partialize: (state) => ({ theme: state.theme, alerts: state.alerts }),
}))
