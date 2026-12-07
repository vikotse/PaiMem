(() => {
  'use strict';
  const key = 'paimem.language';
  const root = document.documentElement;
  const valid = value => value === 'zh' || value === 'en';
  const preferred = () => {
    const explicit = new URL(location.href).searchParams.get('lang');
    let saved;
    try { saved = localStorage.getItem(key); } catch { /* URL and browser preferences remain available. */ }
    const browser = navigator.languages?.[0] || navigator.language || 'en';
    return valid(explicit) ? explicit : valid(saved) ? saved : /^zh(?:-|$)/i.test(browser) ? 'zh' : 'en';
  };
  let language = preferred();
  let ready = false;
  let bindings = [];
  root.lang = language === 'zh' ? 'zh-CN' : 'en';
  root.setAttribute('data-language-pending', '');
  // A failed enhancement must not leave the static report invisible.
  const revealTimer = setTimeout(() => root.removeAttribute('data-language-pending'), 2500);

  function bindTranslations() {
    const data = document.querySelector('#page-translations');
    if (!data) return;
    const translations = JSON.parse(data.textContent);
    bindings = [...document.querySelectorAll('[data-i18n]')].map(element => {
      const en = translations[element.dataset.i18n];
      if (!en) throw new Error(`Missing translation: ${element.dataset.i18n}`);
      const attrs = Object.entries(en.attrs || {}).map(([name, value]) => ({name, zh: element.getAttribute(name), en: value}));
      const text = Object.entries(en.text || {}).map(([position, value]) => {
        const previous = Number(position) ? element.children[Number(position) - 1] : null;
        let node = previous ? previous.nextSibling : element.firstChild;
        if (!node || node.nodeType !== 3) {
          node = document.createTextNode('');
          element.insertBefore(node, previous ? previous.nextSibling : element.firstChild);
        }
        return {node, zh: node.nodeValue, en: value};
      });
      return {element, attrs, text, html: 'html' in en ? {zh: element.innerHTML, en: en.html} : null};
    });
  }

  function updateLinks() {
    const home = new URL(document.querySelector('.site-brand')?.getAttribute('href') || './', location.href);
    const directory = new URL('./', home);
    const pagePaths = new Set(['', 'index.html', 'report/', 'report/index.html'].map(path => new URL(path, directory).pathname));
    document.querySelectorAll('a[href]').forEach(link => {
      if (link.hasAttribute('data-language')) {
        const target = new URL(location.href);
        target.searchParams.set('lang', link.dataset.language);
        link.href = target.href;
        if (link.dataset.language === language) link.setAttribute('aria-current', 'true');
        else link.removeAttribute('aria-current');
        return;
      }
      if (link.getAttribute('href').startsWith('#')) return;
      const target = new URL(link.href, location.href);
      if (target.origin === location.origin && pagePaths.has(target.pathname)) {
        target.searchParams.set('lang', language);
        link.href = target.href;
      }
    });
  }

  function readingPosition() {
    const boundary = (document.querySelector('.site-header')?.getBoundingClientRect().height || 0) + 20;
    let anchor;
    for (const element of document.querySelectorAll('.home-screen, .article-page article > *')) {
      const rect = element.getBoundingClientRect();
      if (rect.top <= boundary && rect.height) anchor = {element, top: rect.top};
      else if (rect.top > boundary) break;
    }
    return anchor;
  }

  function apply(value, {remember = false, writeURL = false, keepPosition = false, announce = true} = {}) {
    if (!valid(value)) return;
    const anchor = keepPosition ? readingPosition() : null;
    language = value;
    root.lang = value === 'zh' ? 'zh-CN' : 'en';
    for (const binding of bindings) {
      for (const attribute of binding.attrs) {
        const text = attribute[value];
        if (text === null) binding.element.removeAttribute(attribute.name);
        else binding.element.setAttribute(attribute.name, text);
      }
      if (binding.html) binding.element.innerHTML = binding.html[value];
      else binding.text.forEach(text => { text.node.nodeValue = text[value]; });
    }
    if (remember) {
      try { localStorage.setItem(key, value); } catch { /* Query parameters preserve the manual choice. */ }
    }
    if (writeURL) {
      const url = new URL(location.href);
      url.searchParams.set('lang', value);
      try { history.replaceState(history.state, '', url.href); } catch { /* Some file previews restrict history. */ }
    }
    updateLinks();
    if (announce) document.dispatchEvent(new CustomEvent('paimem:languagechange', {detail: {language: value}}));
    if (anchor) {
      // Keep the same section or paragraph in view after line wrapping changes.
      const previousBehavior = root.style.scrollBehavior;
      const previousSnap = root.style.scrollSnapType;
      root.style.scrollBehavior = 'auto';
      root.style.scrollSnapType = 'none';
      window.scrollBy({top: anchor.element.getBoundingClientRect().top - anchor.top, behavior: 'instant'});
      requestAnimationFrame(() => {
        root.style.scrollBehavior = previousBehavior;
        root.style.scrollSnapType = previousSnap;
      });
    }
  }

  function init() {
    if (ready) return;
    ready = true;
    try {
      bindTranslations();
      apply(language, {remember: valid(new URL(location.href).searchParams.get('lang')), announce: false});
      document.querySelectorAll('[data-language]').forEach(link => link.addEventListener('click', event => {
        // Modified clicks retain normal link behavior, including opening a new tab.
        if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || event.button > 0) return;
        event.preventDefault();
        apply(link.dataset.language, {remember: true, writeURL: true, keepPosition: true});
      }));
      window.addEventListener('hashchange', updateLinks);
      window.addEventListener('popstate', () => apply(preferred(), {keepPosition: true}));
    } finally {
      clearTimeout(revealTimer);
      root.removeAttribute('data-language-pending');
    }
  }

  window.PaiMemLanguage = {init, get current() { return language; }};
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init, {once: true});
  else init();
})();
