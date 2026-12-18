/** Modal · MASTER-SPEC §9. Backdrop + card, Esc to dismiss, focus trapped to
 *  the card so a keyboard user can't tab into the frozen screen behind it. */

import { h, render } from '../core/dom.js';

let openModal = null;

const FOCUSABLE = 'button, [href], input, select, textarea, [tabindex]:not([tabindex="-1"])';

/**
 * @param {object} opts
 * @param {string} opts.title
 * @param {Node|Array} opts.body
 * @param {Array<Node>} [opts.actions]  buttons for the footer row
 * @param {()=>void} [opts.onClose]
 * @returns {{close:()=>void, setBody:(children:Node|Array)=>void}}
 */
export function modal({ title, body, actions = [], onClose = null }) {
  closeModal();

  const bodyHost = h('div.modal-body', null, body);
  const card = h('div.modal', { role: 'dialog', 'aria-modal': 'true', 'aria-label': title }, [
    h('h2', null, title),
    bodyHost,
    actions.length ? h('div.modal-actions', null, actions) : null,
  ]);

  const backdrop = h('div.modal-backdrop', {
    on: {
      mousedown: (e) => { if (e.target === backdrop) close(); },
    },
  }, card);

  const previousFocus = document.activeElement;

  function onKey(e) {
    if (e.key === 'Escape') {
      e.stopPropagation();
      close();
      return;
    }
    if (e.key !== 'Tab') return;
    const focusable = Array.from(card.querySelectorAll(FOCUSABLE)).filter((n) => !n.disabled);
    if (!focusable.length) return;
    const first = focusable[0];
    const last = focusable[focusable.length - 1];
    if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus(); }
    else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); }
  }

  function close() {
    if (openModal !== handle) return;
    document.removeEventListener('keydown', onKey, true);
    backdrop.remove();
    openModal = null;
    if (previousFocus instanceof HTMLElement) previousFocus.focus();
    onClose?.();
  }

  const handle = { close, setBody: (children) => render(bodyHost, children), card };

  document.getElementById('modal-root').appendChild(backdrop);
  document.addEventListener('keydown', onKey, true);
  card.querySelector(FOCUSABLE)?.focus();
  openModal = handle;
  return handle;
}

export function closeModal() {
  openModal?.close();
}

/** Convenience: a "are you sure" with one primary action. */
export function confirmModal({ title, message, confirmLabel = 'Confirm', danger = false, onConfirm }) {
  const handle = modal({
    title,
    body: h('p', { style: { color: 'var(--text-dim)', margin: '0' } }, message),
    actions: [
      h('button.btn.btn-ghost', { type: 'button', on: { click: () => handle.close() } }, 'Cancel'),
      h('button.btn', {
        type: 'button',
        class: danger ? 'btn-secondary btn-danger' : 'btn-primary',
        on: { click: () => { handle.close(); onConfirm?.(); } },
      }, confirmLabel),
    ],
  });
  return handle;
}
