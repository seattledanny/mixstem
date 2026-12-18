/**
 * Tiny DOM builder. Deliberately not a framework.
 *
 * WHY hand-rolled: MixStem has seven screens and no build step. A 60-line
 * element factory keeps every screen module declarative without shipping a
 * runtime, and — critically — it never interpolates strings into innerHTML, so
 * a track title containing "<" can't break (or inject into) the UI.
 */

/**
 * Build an element.
 *
 * @param {string} tag             tag name, optionally "tag.class.class"
 * @param {object} [attrs]         attributes; special keys:
 *                                 - class/className: string
 *                                 - style: object of CSS props (camelCase or --var)
 *                                 - dataset: object
 *                                 - on: {event: handler}
 *                                 - html: raw string (used ONLY for our own markup)
 * @param {Array|Node|string} [children]
 * @returns {HTMLElement}
 */
export function h(tag, attrs = null, children = null) {
  const [name, ...classes] = String(tag).split('.');
  const el = document.createElement(name || 'div');
  if (classes.length) el.classList.add(...classes);

  if (attrs && typeof attrs === 'object' && !Array.isArray(attrs) && !(attrs instanceof Node)) {
    for (const [key, value] of Object.entries(attrs)) {
      if (value === null || value === undefined || value === false) continue;
      if (key === 'class' || key === 'className') {
        for (const c of String(value).split(/\s+/).filter(Boolean)) el.classList.add(c);
      } else if (key === 'style' && typeof value === 'object') {
        for (const [prop, v] of Object.entries(value)) {
          if (v === null || v === undefined) continue;
          if (prop.startsWith('--')) el.style.setProperty(prop, String(v));
          else el.style[prop] = v;
        }
      } else if (key === 'dataset') {
        Object.assign(el.dataset, value);
      } else if (key === 'on') {
        for (const [evt, fn] of Object.entries(value)) if (fn) el.addEventListener(evt, fn);
      } else if (key === 'html') {
        el.innerHTML = String(value);
      } else if (key === 'text') {
        el.textContent = String(value);
      } else if (value === true) {
        el.setAttribute(key, '');
      } else {
        el.setAttribute(key, String(value));
      }
    }
  } else if (attrs !== null && attrs !== undefined) {
    // Shorthand: h('span', 'text')
    children = attrs;
  }

  append(el, children);
  return el;
}

/** Append children of any shape (node / string / number / nested arrays / null). */
export function append(parent, children) {
  if (children === null || children === undefined || children === false) return parent;
  if (Array.isArray(children)) {
    for (const child of children) append(parent, child);
    return parent;
  }
  parent.appendChild(children instanceof Node ? children : document.createTextNode(String(children)));
  return parent;
}

/** Replace an element's contents in one shot. */
export function render(parent, children) {
  parent.replaceChildren();
  append(parent, children);
  return parent;
}

export const $ = (sel, root = document) => root.querySelector(sel);
export const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

/** Toggle `hidden` on a node without touching its display style. */
export function setHidden(node, hidden) {
  if (!node) return;
  if (hidden) node.setAttribute('hidden', '');
  else node.removeAttribute('hidden');
}

/**
 * Trailing-edge debounce.
 *
 * WHY: the TUNE fields re-plan on the server. Firing POST /api/plan per
 * keystroke would queue a dozen arrangement builds for one typed "32".
 */
export function debounce(fn, wait = 260) {
  let timer = null;
  const wrapped = (...args) => {
    clearTimeout(timer);
    timer = setTimeout(() => fn(...args), wait);
  };
  wrapped.cancel = () => clearTimeout(timer);
  wrapped.flush = (...args) => { clearTimeout(timer); fn(...args); };
  return wrapped;
}

/**
 * ⓘ tooltip trigger. MASTER-SPEC §9 hard rule: the tooltip triggers from the
 * icon only, never from the parent label — so this returns a standalone button
 * and manages its own floating panel.
 */
export function infoTip(text) {
  let panel = null;

  const hide = () => { panel?.remove(); panel = null; };

  const show = () => {
    hide();
    panel = h('div.tooltip', { role: 'tooltip' }, text);
    document.body.appendChild(panel);
    const box = btn.getBoundingClientRect();
    const panelBox = panel.getBoundingClientRect();
    const left = Math.max(8, Math.min(box.left, window.innerWidth - panelBox.width - 8));
    const above = box.top > panelBox.height + 16;
    panel.style.left = `${left}px`;
    panel.style.top = above ? `${box.top - panelBox.height - 8}px` : `${box.bottom + 8}px`;
  };

  const btn = h('button.info-tip', {
    type: 'button',
    'aria-label': 'More info',
    on: { mouseenter: show, mouseleave: hide, focus: show, blur: hide, click: (e) => e.preventDefault() },
  }, 'i');

  return btn;
}
