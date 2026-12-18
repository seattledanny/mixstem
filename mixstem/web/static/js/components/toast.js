/** Toast · MASTER-SPEC §9. Transient confirmation only — never an error the
 *  user needs to act on (those are banners, §11). */

import { h } from '../core/dom.js';

const DEFAULT_MS = 2600;

function root() {
  return document.getElementById('toast-root');
}

export function toast(message, { error = false, ms = DEFAULT_MS } = {}) {
  const host = root();
  if (!host) return;
  const node = h('div.toast', { class: error ? 'is-error' : null, role: 'status' }, message);
  host.appendChild(node);
  setTimeout(() => {
    node.style.transition = `opacity var(--motion-quick) var(--ease-out-quart)`;
    node.style.opacity = '0';
    setTimeout(() => node.remove(), 200);
  }, ms);
}

export const toastError = (message) => toast(message, { error: true, ms: 4200 });
